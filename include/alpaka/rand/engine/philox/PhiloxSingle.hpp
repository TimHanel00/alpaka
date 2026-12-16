/* Copyright 2022 Jiri Vyskocil, Rene Widera, Bernhard Manfred Gruber
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/core/common.hpp"

#include "alpaka/rand/engine/philox/PhiloxBaseCommon.hpp"
#include "alpaka/rand/engine/philox/multiplyAndSplit64to32.hpp"

#include <utility>

namespace alpaka::rand::engine::internal
{


    /** Philox engine generating a single number
     *
     * This engine's operator() will return a single number. Since the result is the same size as the counter,
     * and so it contains more than one number, it has to be stored between individual invocations of
     * operator(). Additionally a pointer has to be stored indicating which part of the result array is to be
     * returned next.
     *
     * @tparam T_Params Basic parameters for the Philox algorithm
     */
    template<typename T_Params>
    class PhiloxSingle : public PhiloxBaseCommon<T_Params, PhiloxSingle<T_Params>>
    {
    public:
        using Base = PhiloxBaseCommon<T_Params, PhiloxSingle<T_Params>>;

        /// Counter type
        using Counter = typename Base::Counter;
        /// Key type
        using Key = typename Base::Key;
        using State = PhiloxState<Counter, Key, PhiloxSingle<T_Params>>;


    protected:
        /** Advance internal counter to the next value
         *
         * Advances the full internal counter array, resets the position pointer and stores the intermediate
         * result to be recalled when the user requests a number.
         */
        ALPAKA_FN_INLINE constexpr void advanceState()
        {
            this->advanceCounter(this->state.counter);
            this->state.result = this->nRounds(this->state.counter, this->state.key);
            this->state.position = 0;
        }

        /** Get the next random number and advance internal state
         *
         * The intermediate result stores N = TParams::counterSize numbers. If all of them are given out (or no
         * block is computed yet), generate a new intermediate result first (this also resets the pointer to the
         * position of the actual number). Finally, we return the actual number.
         *
         * @return The next random number
         */
        ALPAKA_FN_INLINE constexpr auto nextNumber()
        {
            if(this->state.position == T_Params::counterSize)
            {
                advanceState();
            }
            // Element zero will always contain the next valid random number.
            auto result = this->state.result[0];
            ++this->state.position;
            /* Shift state results to allow hard coded access to element zero.
             * This will avoid high register usage on NVIDIA devices.
             * @todo Check if this shifting of the result vector is decreasing CPU performance.
             *       If so this optimization for GPUs (mostly NVIDIA/AMD) should be made optional.
             */
            this->state.result[0] = this->state.result[1];
            this->state.result[1] = this->state.result[2];
            this->state.result[2] = this->state.result[3];

            return result;
        }

        /// Skips the next \a count numbers of the current block.
        /// Requires state.position + count <= T_Params::counterSize.
        ALPAKA_FN_INLINE constexpr void skipInBlock(std::uint32_t count)
        {
            this->state.position += count;
            for(; count > 0; --count)
            {
                // Element zero always contains the next number, see nextNumber().
                this->state.result[0] = this->state.result[1];
                this->state.result[1] = this->state.result[2];
                this->state.result[2] = this->state.result[3];
            }
        }

        /** Skips the next \a offset numbers
         *
         * position == counterSize means that the block after the stored one is computed with the next number, so
         * the next number has index 4 (counter - 1) + position in the subsequence.
         */
        ALPAKA_FN_INLINE constexpr void skip(uint64_t offset)
        {
            static_assert(T_Params::counterSize == 4, "Only counterSize 4 is supported.");
            // Split before adding, position + offset may overflow.
            uint64_t const inBlock = this->state.position + offset % T_Params::counterSize;
            if(offset < T_Params::counterSize && inBlock <= T_Params::counterSize)
            {
                skipInBlock(static_cast<std::uint32_t>(offset));
                return;
            }
            uint64_t const blocks = offset / T_Params::counterSize + inBlock / T_Params::counterSize;
            auto const lane = static_cast<std::uint32_t>(inBlock % T_Params::counterSize);
            // The target block is computed lazily, only a target inside a block needs it now.
            this->skip4(blocks - 1u);
            this->state.position = T_Params::counterSize;
            if(lane != 0u)
            {
                advanceState();
                skipInBlock(lane);
            }
        }

    public:
        /** Construct a new Philox engine with single-value output
         *
         * @param seed Set the Philox generator key
         * @param subsequence Select a subsequence of size 2^64
         * @param offset Skip \a offset numbers from the start of the subsequence
         */
        constexpr PhiloxSingle(uint64_t seed = 0, uint64_t subsequence = 0, uint64_t offset = 0)
            : Base(State{{0, 0, 0, 0}, {low32Bits(seed), high32Bits(seed)}, {0, 0, 0, 0}, T_Params::counterSize})
        {
            this->skipSubsequence(subsequence);
            this->skip4(offset / T_Params::counterSize);
            // The first block is computed with the first number, only a start within a block needs it now.
            if(offset % T_Params::counterSize != 0u)
            {
                advanceState();
                skipInBlock(static_cast<std::uint32_t>(offset % T_Params::counterSize));
            }
        }

        /** Skip the next \a count numbers
         *
         * Same as \a count calls of operator(), but in constant time. Mirrors std engines' discard().
         */
        ALPAKA_FN_INLINE constexpr void discard(uint64_t count)
        {
            if(this->state.position == T_Params::counterSize)
            {
                // at a block boundary (e.g. a fresh engine at a multiple of 4): only the counter moves
                this->skip4(count / T_Params::counterSize);
                auto const lane = static_cast<std::uint32_t>(count % T_Params::counterSize);
                if(lane != 0u)
                {
                    advanceState();
                    skipInBlock(lane);
                }
                return;
            }
            skip(count);
        }

        /** Get the next random number
         *
         * @return The next random number
         */
        ALPAKA_FN_INLINE constexpr auto operator()()
        {
            return nextNumber();
        }
    };
} // namespace alpaka::rand::engine::internal
