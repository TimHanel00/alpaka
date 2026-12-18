/* Copyright 2026 Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <cstdint>

namespace alpaka::rand::trait
{
    /** Number of values a distribution draws from an engine until all numbers the engine computes at once are used
     *
     * Specialize Op for your own accelerators, distributions and engines.
     *
     * @see rand::getNumValuesPerChunk()
     */
    struct GetNumValuesPerChunk
    {
        template<typename T_Acc, typename T_Distribution, typename T_Engine>
        struct Op
        {
            constexpr uint32_t operator()(T_Acc const&, T_Distribution const&, T_Engine const&) const
            {
                static_assert(
                    sizeof(T_Acc) && false,
                    "GetNumValuesPerChunk is not defined for the accelerator, distribution and engine.");
                return 1u;
            }
        };
    };
} // namespace alpaka::rand::trait
