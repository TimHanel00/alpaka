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
    /** Reference: the loop of the random number tutorial with rand::getEngineChunk(). */
    template<uint32_t T_elemPerChunk>
    struct ChunkLoopKernel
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
                auto chunkDistribution = distribution;
                for(auto idx : onAcc::makeIdxMap(acc, onAcc::worker::thread, elements))
                    out[idx] = chunkDistribution(chunkEngine);
            }
        }
    };

    /** rand::generate() with a work group of all threads in the grid. */
    template<uint32_t T_elemPerChunk>
    struct GenerateKernel
    {
        ALPAKA_FN_ACC void operator()(
            auto const& acc,
            concepts::IMdSpan auto out,
            auto const& engine,
            auto const& distribution) const
        {
            rand::generate<T_elemPerChunk>(acc, onAcc::worker::threadsInGrid, engine, distribution, out);
        }
    };

    uint32_t countMismatches(auto const& hostA, auto const& hostB, auto const& extents)
    {
        uint32_t mismatches = 0u;
        for(auto idx : IdxRange{extents})
            mismatches += hostA[idx] == hostB[idx] ? 0u : 1u;
        return mismatches;
    }

    /** onHost::rand() and rand::generate() give the values of the tutorial loop. */
    template<uint32_t T_elemPerChunk>
    void checkRand(auto const& deviceExec, auto const& engine, auto const& distribution, auto const& extents)
    {
        onHost::Device device = test::getDevice(deviceExec);
        concepts::Executor auto exec = test::getExecutor(deviceExec);
        auto queue = device.makeQueue(queueKind::blocking);

        using Value = typename ALPAKA_TYPEOF(distribution)::ResultType;
        auto expected = onHost::alloc<Value>(device, extents);
        auto values = onHost::allocLike(device, expected);
        auto hostExpected = onHost::allocHostLike(expected);
        auto hostValues = onHost::allocHostLike(values);

        // an odd number of workers: chunks of one worker are not neighbours
        auto const sevenWorkers = onHost::getFrameSpec(device, exec, ALPAKA_TYPEOF(extents)::fill(1u).rAssign(7u));
        queue.enqueue(sevenWorkers, KernelBundle{ChunkLoopKernel<T_elemPerChunk>{}, expected, engine, distribution});
        onHost::memcpy(queue, hostExpected, expected);

        onHost::fill(queue, values, Value{-1});
        onHost::rand<T_elemPerChunk>(queue, exec, engine, distribution, values);
        onHost::memcpy(queue, hostValues, values);
        onHost::wait(queue);
        INFO("onHost::rand, elements per chunk " << T_elemPerChunk);
        CHECK(countMismatches(hostValues, hostExpected, extents) == 0u);

        onHost::fill(queue, values, Value{-1});
        queue.enqueue(sevenWorkers, KernelBundle{GenerateKernel<T_elemPerChunk>{}, values, engine, distribution});
        onHost::memcpy(queue, hostValues, values);
        onHost::wait(queue);
        INFO("rand::generate, elements per chunk " << T_elemPerChunk);
        CHECK(countMismatches(hostValues, hostExpected, extents) == 0u);
    }

    void checkEngine(auto const& deviceExec, auto const& engine, auto const& distribution)
    {
        checkRand<4u>(deviceExec, engine, distribution, Vec{1000u});
        checkRand<6u>(deviceExec, engine, distribution, Vec{1000u});
        // rows of even length: NormalReal needs every chunk to start at an even number
        checkRand<4u>(deviceExec, engine, distribution, Vec{5u, 202u});
    }

    void checkUniform(auto const& deviceExec, auto const& engine)
    {
        checkEngine(deviceExec, engine, rand::distribution::UniformReal<float>{});
        checkEngine(deviceExec, engine, rand::distribution::UniformReal<double>{});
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

TEMPLATE_LIST_TEST_CASE("onHost::rand with Philox4x32x10", "[rand]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    rand::engine::Philox4x32x10 engine(1234u, 5u);
    checkUniform(deviceExec, engine);
    checkNormal(deviceExec, engine);
    // an engine that already drew numbers: its position belongs to the first number
    engine.discard(3u);
    checkUniform(deviceExec, engine);
}

TEMPLATE_LIST_TEST_CASE("onHost::rand with Philox4x32x10Vector", "[rand]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    // NormalReal does not take vector engines
    checkUniform(deviceExec, rand::engine::Philox4x32x10Vector{1234u, 5u});
}

TEMPLATE_LIST_TEST_CASE("onHost::rand with std engines", "[rand]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    if constexpr(isHostExecutor<ALPAKA_TYPEOF(test::getExecutor(deviceExec))>)
    {
        checkUniform(deviceExec, std::mt19937{1234u});
        checkNormal(deviceExec, std::mt19937_64{1234u});
    }
    else
        SKIP("std engines run on host executors only");
}

TEMPLATE_LIST_TEST_CASE("onHost::rand with the default executor", "[rand]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    concepts::Executor auto exec = test::getExecutor(deviceExec);
    auto queue = device.makeQueue(queueKind::blocking);

    rand::engine::Philox4x32x10 const engine(42u);
    rand::distribution::UniformReal<float> const uniform;
    auto withExec = onHost::alloc<float>(device, Vec{777u});
    auto withDefault = onHost::allocLike(device, withExec);
    auto hostWithExec = onHost::allocHostLike(withExec);
    auto hostWithDefault = onHost::allocHostLike(withDefault);

    // the executor does not change the values
    onHost::rand(queue, exec, engine, uniform, withExec);
    onHost::rand(queue, engine, uniform, withDefault);
    onHost::memcpy(queue, hostWithExec, withExec);
    onHost::memcpy(queue, hostWithDefault, withDefault);
    onHost::wait(queue);
    CHECK(countMismatches(hostWithExec, hostWithDefault, Vec{777u}) == 0u);
}
