/* Copyright 2026 Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/core/common.hpp"
#include "alpaka/onAcc/Acc.hpp"
#include "alpaka/rand/concepts.hpp"
#include "alpaka/rand/trait.hpp"

#include <cstdint>

namespace alpaka::rand
{
    /** Number of values a distribution draws from an engine until all numbers the engine computes at once are used
     *
     * A counter-based engine computes its numbers in blocks, e.g. Philox4x32x10 computes four 32-bit numbers at once.
     * If every chunk of values gets its own engine, a chunk of this many values uses all numbers of a block and none
     * is computed in vain. Any multiple of the chunk size is fine, too.
     *
     * The value depends on the types only and is known at compile time.
     *
     * @param acc accelerator
     * @param distribution distribution the values are drawn with
     * @param engine engine the distribution draws from
     * @return number of values in a chunk
     */
    constexpr uint32_t getNumValuesPerChunk(
        onAcc::concepts::Acc auto const& acc,
        auto const& distribution,
        concepts::UniformRandomEngine auto const& engine)
    {
        return trait::GetNumValuesPerChunk::
            Op<ALPAKA_TYPEOF(acc), ALPAKA_TYPEOF(distribution), ALPAKA_TYPEOF(engine)>{}(acc, distribution, engine);
    }
} // namespace alpaka::rand
