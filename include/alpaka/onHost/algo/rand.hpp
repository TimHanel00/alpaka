/* Copyright 2026 Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/api/trait.hpp"
#include "alpaka/core/common.hpp"
#include "alpaka/onAcc/interface.hpp"
#include "alpaka/onHost/Device.hpp"
#include "alpaka/onHost/Queue.hpp"
#include "alpaka/rand/concepts.hpp"
#include "alpaka/rand/engineChunk.hpp"
#include "alpaka/rand/generate.hpp"

#include <cstdint>
#include <type_traits>

namespace alpaka::onHost
{
    namespace internal
    {
        template<uint32_t T_elemPerChunk>
        struct RandKernel
        {
            ALPAKA_FN_ACC void operator()(
                onAcc::concepts::Acc auto const& acc,
                auto const& engine,
                auto const& distribution,
                alpaka::concepts::IMdSpan auto out) const
            {
                alpaka::rand::generate<T_elemPerChunk>(acc, onAcc::worker::threadsInGrid, engine, distribution, out);
            }
        };
    } // namespace internal

    /** Fill data with values of a distribution, drawn from one engine
     *
     * Enqueues rand::generate(): the values depend only on the engine, its position and T_elemPerChunk, not on the
     * executor or the device, see rand::getEngineChunk(). To draw further values from the same engine, copy it and
     * discard() the numbers used by this call, or use another seed or subsequence.
     *
     * @code
     * onHost::rand(queue, rand::engine::Philox4x32x10{seed}, rand::distribution::UniformReal<float>{}, buffer);
     * @endcode
     *
     * @tparam T_elemPerChunk elements per chunk, see rand::getEngineChunk()
     * @param queue The queue to execute the algorithm.
     * @param exec The executor to use for the kernel execution.
     * @param engine random engine, must be usable on the device of the queue
     * @param distribution result type must be convertible to the value type of out
     * @param out data to fill, any kind of alpaka View/MdSpan
     * @{
     */
    template<uint32_t T_elemPerChunk = 4u, typename T_Device, alpaka::concepts::QueuePolicyList T_Policies>
    inline void rand(
        Queue<T_Device, T_Policies> const& queue,
        alpaka::concepts::Executor auto const exec,
        alpaka::rand::concepts::UniformRandomEngine auto const& engine,
        auto const& distribution,
        alpaka::concepts::IMdSpan auto&& out)
    {
        using Value = std::invoke_result_t<ALPAKA_TYPEOF(distribution)&, ALPAKA_TYPEOF(engine)&>;
        auto const chunks = alpaka::rand::getEngineChunk<Value, T_elemPerChunk>(engine, onHost::getExtents(out));
        auto const frameSpec = getFrameSpec(queue.getDevice(), exec, chunks.getIdxRange().getEndMd());
        queue.enqueue(
            frameSpec,
            KernelBundle{internal::RandKernel<T_elemPerChunk>{}, engine, distribution, ALPAKA_FORWARD(out)});
    }

    /** The default executor of the device is used. */
    template<uint32_t T_elemPerChunk = 4u, typename T_Device, alpaka::concepts::QueuePolicyList T_Policies>
    inline void rand(
        Queue<T_Device, T_Policies> const& queue,
        alpaka::rand::concepts::UniformRandomEngine auto const& engine,
        auto const& distribution,
        alpaka::concepts::IMdSpan auto&& out)
    {
        rand<T_elemPerChunk>(queue, exec::anyExecutor, engine, distribution, ALPAKA_FORWARD(out));
    }

    /** @} */
} // namespace alpaka::onHost
