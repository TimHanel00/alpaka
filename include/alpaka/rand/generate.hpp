/* Copyright 2026 Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/core/common.hpp"
#include "alpaka/onAcc/interface.hpp"
#include "alpaka/rand/concepts.hpp"
#include "alpaka/rand/engineChunk.hpp"

#include <cstdint>
#include <type_traits>

namespace alpaka::rand
{
    /** Fill out with values of a distribution, drawn in chunks of one engine
     *
     * The same values as the loop over getEngineChunk(), see there: they depend only on the engine, its position and
     * T_elemPerChunk, not on the work group or the accelerator, and no engine number is skipped or used twice.
     * Every chunk draws with its own copy of the distribution.
     *
     * @code
     * rand::generate(acc, onAcc::worker::threadsInGrid, engine, rand::distribution::UniformReal<float>{}, out);
     * @endcode
     *
     * @tparam T_elemPerChunk elements per chunk, see getEngineChunk()
     * @param workGroup threads which fill out together, e.g. onAcc::worker::threadsInGrid
     * @param engine not changed, its current position belongs to the first number
     * @param distribution result type must be convertible to the value type of out
     * @param out data to fill
     */
    template<uint32_t T_elemPerChunk = 4u>
    ALPAKA_FN_ACC constexpr void generate(
        auto const& acc,
        auto const workGroup,
        concepts::UniformRandomEngine auto const& engine,
        auto const& distribution,
        alpaka::concepts::IMdSpan auto&& out)
    {
        using Engine = ALPAKA_TYPEOF(engine);
        using Distribution = ALPAKA_TYPEOF(distribution);
        using Value = std::invoke_result_t<Distribution&, Engine&>;
        auto const chunks = getEngineChunk<Value, T_elemPerChunk>(engine, out.getExtents());
        for(auto chunk : onAcc::makeIdxMap(acc, workGroup, chunks.getIdxRange()))
        {
            auto [chunkEngine, elements] = chunks[chunk];
            Distribution chunkDistribution = distribution;
            for(auto idx : onAcc::makeIdxMap(acc, onAcc::worker::thread, elements))
                out[idx] = chunkDistribution(chunkEngine);
        }
    }
} // namespace alpaka::rand
