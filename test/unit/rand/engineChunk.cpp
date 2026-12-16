/* Copyright 2026 Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/meta/TypeListOps.hpp>

#include <alpakaTest/deviceHelper.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <random>

using namespace alpaka;

using TestBackends = std::decay_t<decltype(onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors))>;

namespace
{
    /** Fill out with chunks of rand::getEngineChunk(), as in the random number tutorial. */
    template<uint32_t T_elemPerChunk>
    struct ChunkKernel
    {
        ALPAKA_FN_ACC void operator()(
            auto const& acc,
            concepts::IMdSpan auto out,
            auto const& engine,
            auto const& distribution) const
        {
            using Value = alpaka::GetValueType_t<ALPAKA_TYPEOF(out)>;
            auto const chunks = rand::getEngineChunk<Value, T_elemPerChunk>(engine, out.getExtents());
            for(auto chunk : onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, chunks.getIdxRange()))
            {
                auto [chunkEngine, elements] = chunks[chunk];
                // a new distribution per chunk: NormalReal keeps the second value of a pair
                auto chunkDistribution = distribution;
                for(auto idx : onAcc::makeIdxMap(acc, onAcc::worker::thread, elements))
                    out[idx] = chunkDistribution(chunkEngine);
            }
        }
    };

    /** Reference: one thread draws all values from one engine, value j to stream[j]. */
    struct SequentialKernel
    {
        ALPAKA_FN_ACC void operator()(
            auto const& acc,
            concepts::IMdSpan auto stream,
            auto const& engine,
            auto const& distribution) const
        {
            auto sequentialEngine = engine;
            auto sequentialDistribution = distribution;
            for(auto idx : onAcc::makeIdxMap(acc, onAcc::worker::thread, IdxRange{stream.getExtents()}))
                stream[idx] = sequentialDistribution(sequentialEngine);
        }
    };

    /** Number in the sequence of the element x of a row with rowLength elements, see getEngineChunk() */
    template<uint32_t T_elemPerChunk>
    uint32_t tiledNumber(uint32_t x, uint32_t rowLength)
    {
        constexpr uint32_t chunksPerTile = 32u;
        constexpr uint32_t elemPerTile = chunksPerTile * T_elemPerChunk;
        uint32_t const tileBegin = x / elemPerTile * elemPerTile;
        if(rowLength - tileBegin < elemPerTile)
            return x;
        uint32_t const offset = x - tileBegin;
        return tileBegin + offset % chunksPerTile * T_elemPerChunk + offset / chunksPerTile;
    }

    /** Compare the chunked values with the sequential ones for several numbers of workers. */
    template<uint32_t T_elemPerChunk>
    void checkChunks(auto const& deviceExec, auto const& engine, auto const& distribution, auto const& extents)
    {
        onHost::Device device = test::getDevice(deviceExec);
        concepts::Executor auto exec = test::getExecutor(deviceExec);
        auto queue = device.makeQueue(queueKind::blocking);

        using Value = typename ALPAKA_TYPEOF(distribution)::ResultType;
        auto stream = onHost::alloc<Value>(device, Vec{extents.product()});
        auto values = onHost::alloc<Value>(device, extents);
        auto hostStream = onHost::allocHostLike(stream);
        auto hostValues = onHost::allocHostLike(values);

        queue.enqueue(
            onHost::getFrameSpec(device, exec, Vec{1u}),
            KernelBundle{SequentialKernel{}, stream, engine, distribution});
        onHost::memcpy(queue, hostStream, stream);
        onHost::wait(queue);

        for(uint32_t numWorkers : {1u, 7u, 1024u})
        {
            onHost::fill(queue, values, Value{-1});
            queue.enqueue(
                onHost::getFrameSpec(device, exec, ALPAKA_TYPEOF(extents)::fill(1u).rAssign(numWorkers)),
                KernelBundle{ChunkKernel<T_elemPerChunk>{}, values, engine, distribution});
            onHost::memcpy(queue, hostValues, values);
            onHost::wait(queue);

            uint32_t mismatches = 0u;
            for(auto idx : IdxRange{extents})
            {
                uint32_t const rowBegin = linearize(extents, idx.rAssign(0u));
                uint32_t const number = rowBegin + tiledNumber<T_elemPerChunk>(idx.back(), extents.back());
                mismatches += hostValues[idx] == hostStream[Vec{number}] ? 0u : 1u;
            }
            INFO("workers " << numWorkers << ", elements per chunk " << T_elemPerChunk);
            CHECK(mismatches == 0u);
        }
    }

    /** Default chunk size and two others, in one and two dimensions. */
    void checkEngine(auto const& deviceExec, auto const& engine, auto const& distribution)
    {
        // 7 full tiles of 128 elements and a last tile of 104
        checkChunks<4u>(deviceExec, engine, distribution, Vec{1000u});
        // full tiles only
        checkChunks<4u>(deviceExec, engine, distribution, Vec{1024u});
        // 6 starts chunks inside a Philox block of 4 numbers
        checkChunks<6u>(deviceExec, engine, distribution, Vec{1000u});
        checkChunks<64u>(deviceExec, engine, distribution, Vec{5000u});
        // rows of even length: NormalReal needs every chunk to start at an even number
        checkChunks<4u>(deviceExec, engine, distribution, Vec{5u, 202u});
        checkChunks<6u>(deviceExec, engine, distribution, Vec{5u, 202u});
    }

    void checkUniform(auto const& deviceExec, auto const& engine)
    {
        checkEngine(deviceExec, engine, rand::distribution::UniformReal<float>{});
        checkEngine(deviceExec, engine, rand::distribution::UniformReal<double>{});
        checkEngine(deviceExec, engine, rand::distribution::UniformReal{-1.0f, 1.0f, rand::interval::oc});
    }

    void checkNormal(auto const& deviceExec, auto const& engine)
    {
        checkEngine(deviceExec, engine, rand::distribution::NormalReal<float>{});
        checkEngine(deviceExec, engine, rand::distribution::NormalReal<double>{3.0, 0.5});
    }

    template<typename T_Exec>
    constexpr bool isHostExecutor
        = meta::Contains<Tuple<exec::CpuSerial, exec::CpuOmpBlocks, exec::CpuTbbBlocks>, T_Exec>::value;
} // namespace

TEMPLATE_LIST_TEST_CASE("getEngineChunk with Philox4x32x10", "[rand]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    rand::engine::Philox4x32x10 const engine(1234u, 5u);
    checkUniform(deviceExec, engine);
    checkNormal(deviceExec, engine);
}

TEMPLATE_LIST_TEST_CASE("getEngineChunk with Philox4x32x10Vector", "[rand]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    // NormalReal does not take vector engines
    checkUniform(deviceExec, rand::engine::Philox4x32x10Vector{1234u, 5u});
}

TEMPLATE_LIST_TEST_CASE("getEngineChunk with std engines", "[rand]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    if constexpr(isHostExecutor<ALPAKA_TYPEOF(test::getExecutor(deviceExec))>)
    {
        // std engines can not jump: discard(n) takes n steps, fine for small data
        checkUniform(deviceExec, std::mt19937{1234u});
        checkNormal(deviceExec, std::mt19937{1234u});
        checkUniform(deviceExec, std::mt19937_64{1234u});
        checkNormal(deviceExec, std::mt19937_64{1234u});
    }
    else
        SKIP("std engines run on host executors only");
}

TEST_CASE("getEngineChunk positions like discard", "[rand]")
{
    // discard() of both Philox engines equals the same number of calls, also inside a block
    for(uint64_t count : {0u, 1u, 3u, 4u, 5u, 1000u, 1001u})
    {
        rand::engine::Philox4x32x10 jumped(7u, 3u);
        rand::engine::Philox4x32x10 stepped(7u, 3u);
        static_cast<void>(jumped());
        static_cast<void>(stepped());
        jumped.discard(count);
        for(uint64_t i = 0u; i < count; ++i)
            static_cast<void>(stepped());
        for(int i = 0; i < 9; ++i)
            CHECK(jumped() == stepped());

        rand::engine::Philox4x32x10Vector jumpedVector(7u, 3u);
        rand::engine::Philox4x32x10Vector steppedVector(7u, 3u);
        jumpedVector.discard(count);
        for(uint64_t i = 0u; i < count; ++i)
            static_cast<void>(steppedVector());
        CHECK(jumpedVector() == steppedVector());
    }
}

TEST_CASE("getEngineChunk tiles", "[rand]")
{
    rand::engine::Philox4x32x10 const engine(7u, 3u);
    // 300 elements: two full tiles of 128 elements, then 44 elements in order
    auto const chunks = rand::getEngineChunk<float>(engine, Vec{300u});
    CHECK(chunks.getIdxRange().getEndMd() == Vec{96u});

    // chunk 33: second tile, lane 1, numbers 132 ... 135 to the elements 129, 161, 193, 225
    auto [fullEngine, fullElements] = chunks[Vec{33u}];
    CHECK(fullElements.getBeginMd() == Vec{129u});
    CHECK(fullElements.getEndMd() == Vec{256u});
    CHECK(fullElements.getStrideMd() == Vec{32u});
    auto expected = engine;
    expected.discard(132u);
    CHECK(fullEngine() == expected());

    // chunk 65: last tile, lane 1, numbers 260 ... 263 to the elements 260 ... 263
    auto [lastEngine, lastElements] = chunks[Vec{65u}];
    CHECK(lastElements.getBeginMd() == Vec{260u});
    CHECK(lastElements.getEndMd() == Vec{264u});
    CHECK(lastElements.getStrideMd() == Vec{1u});
    auto expectedLast = engine;
    expectedLast.discard(260u);
    CHECK(lastEngine() == expectedLast());

    // chunk 95: lane 31 of the last tile has no elements
    auto const empty = chunks[Vec{95u}].elements;
    CHECK(empty.getBeginMd() == empty.getEndMd());
}
