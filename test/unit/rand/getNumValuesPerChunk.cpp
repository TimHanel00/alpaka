/* Copyright 2026 Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>

#include <alpakaTest/deviceHelper.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>

using namespace alpaka;

using TestBackends = std::decay_t<decltype(onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors))>;

namespace
{
    using Engine = rand::engine::Philox4x32x10;

    /** Fill out with one engine per chunk, as in the random number tutorial. */
    struct ChunkKernel
    {
        ALPAKA_FN_ACC void operator()(
            auto const& acc,
            concepts::IMdSpan auto out,
            uint32_t seed,
            auto const& distribution) const
        {
            uint32_t const chunkSize = rand::getNumValuesPerChunk(acc, distribution, Engine{});
            auto const numElements = static_cast<uint32_t>(out.getExtents().x());
            for(auto [chunkBegin] : onAcc::makeIdxMap(
                    acc,
                    onAcc::worker::threadsInGrid,
                    IdxRange{Vec{0u}, Vec{numElements}, Vec{chunkSize}}))
            {
                Engine engine(seed, chunkBegin / chunkSize);
                auto chunkDistribution = distribution;
                for(uint32_t i = chunkBegin; i < chunkBegin + chunkSize && i < numElements; ++i)
                    out[i] = chunkDistribution(engine);
            }
        }
    };

    /** The values depend only on the seed: compare runs with several numbers of workers on the same device. */
    void checkWorkers(auto const& deviceExec, auto const& distribution, uint32_t numElements)
    {
        onHost::Device device = test::getDevice(deviceExec);
        concepts::Executor auto exec = test::getExecutor(deviceExec);
        auto queue = device.makeQueue(queueKind::blocking);

        using Value = typename ALPAKA_TYPEOF(distribution)::ResultType;
        auto values = onHost::alloc<Value>(device, Vec{numElements});
        auto hostReference = onHost::allocHostLike(values);
        auto hostValues = onHost::allocHostLike(values);

        auto run = [&](uint32_t numWorkers, auto& hostOut)
        {
            onHost::fill(queue, values, Value{-1});
            queue.enqueue(
                onHost::getFrameSpec(device, exec, Vec{numWorkers}),
                KernelBundle{ChunkKernel{}, values, 1234u, distribution});
            onHost::memcpy(queue, hostOut, values);
            onHost::wait(queue);
        };

        run(1u, hostReference);
        for(uint32_t numWorkers : {7u, 1024u})
        {
            run(numWorkers, hostValues);
            uint32_t mismatches = 0u;
            for(uint32_t i = 0u; i < numElements; ++i)
                mismatches += hostValues[Vec{i}] == hostReference[Vec{i}] && hostValues[Vec{i}] != Value{-1} ? 0u : 1u;
            INFO("workers " << numWorkers << ", elements " << numElements);
            CHECK(mismatches == 0u);
        }
    }

    /** Draw one chunk and report the chunk size, the next number and the first number of the second block. */
    struct OneChunkKernel
    {
        ALPAKA_FN_ACC void operator()(auto const& acc, concepts::IMdSpan auto out, auto const& distribution) const
        {
            uint32_t const chunkSize = rand::getNumValuesPerChunk(acc, distribution, Engine{});
            Engine engine(7u, 3u);
            auto chunkDistribution = distribution;
            for(uint32_t i = 0u; i < chunkSize; ++i)
                static_cast<void>(chunkDistribution(engine));
            Engine secondBlock(7u, 3u, Engine::EngineParams::counterSize);
            out[0u] = chunkSize;
            out[1u] = engine();
            out[2u] = secondBlock();
        }
    };

    /** A chunk uses all numbers of one Philox block: the next number is the first of the second block. */
    void checkUsesOneBlock(auto const& deviceExec, auto const& distribution, uint32_t expectedNumValues)
    {
        onHost::Device device = test::getDevice(deviceExec);
        concepts::Executor auto exec = test::getExecutor(deviceExec);
        auto queue = device.makeQueue(queueKind::blocking);

        auto result = onHost::alloc<uint32_t>(device, Vec{3u});
        auto hostResult = onHost::allocHostLike(result);
        queue.enqueue(
            onHost::getFrameSpec(device, exec, Vec{1u}),
            KernelBundle{OneChunkKernel{}, result, distribution});
        onHost::memcpy(queue, hostResult, result);
        onHost::wait(queue);

        CHECK(hostResult[Vec{0u}] == expectedNumValues);
        CHECK(hostResult[Vec{1u}] == hostResult[Vec{2u}]);
    }
} // namespace

TEMPLATE_LIST_TEST_CASE("getNumValuesPerChunk uses all numbers of a Philox block", "[rand]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    checkUsesOneBlock(deviceExec, rand::distribution::UniformReal<float>{}, 4u);
    checkUsesOneBlock(deviceExec, rand::distribution::UniformReal<double>{}, 2u);
    checkUsesOneBlock(deviceExec, rand::distribution::UniformReal{-1.0f, 1.0f, rand::interval::oc}, 4u);
    checkUsesOneBlock(deviceExec, rand::distribution::NormalReal<float>{}, 4u);
    checkUsesOneBlock(deviceExec, rand::distribution::NormalReal<double>{3.0, 0.5}, 2u);
}

TEMPLATE_LIST_TEST_CASE("getNumValuesPerChunk chunks do not depend on the number of workers", "[rand]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    for(uint32_t numElements : {1u, 5u, 1000u, 1027u})
    {
        checkWorkers(deviceExec, rand::distribution::UniformReal<float>{}, numElements);
        checkWorkers(deviceExec, rand::distribution::UniformReal<double>{}, numElements);
        checkWorkers(deviceExec, rand::distribution::NormalReal<float>{}, numElements);
        checkWorkers(deviceExec, rand::distribution::NormalReal<double>{3.0, 0.5}, numElements);
    }
}
