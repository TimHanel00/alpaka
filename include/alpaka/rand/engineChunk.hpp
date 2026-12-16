/* Copyright 2026 Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/Vec.hpp"
#include "alpaka/core/common.hpp"
#include "alpaka/mem/IdxRange.hpp"
#include "alpaka/rand/concepts.hpp"
#include "alpaka/rand/distribution/UniformReal.hpp"

#include <cstdint>

namespace alpaka::rand
{
    /** Engine and elements of one chunk, see getEngineChunk() */
    template<typename T_Engine, typename T_IdxRange>
    struct EngineChunk
    {
        /** engine positioned at the first number of the chunk */
        T_Engine engine;
        /** indices of the elements of the chunk, in the order they draw */
        T_IdxRange elements;
    };

    /** Chunks of a data range, each with its own position in the sequence of one engine, see getEngineChunk() */
    template<
        typename T_Engine,
        alpaka::concepts::Vector T_Extents,
        uint32_t T_elemPerChunk,
        uint32_t T_callsPerElement>
    struct EngineChunks
    {
        /** chunks of a tile; neighbouring chunks write neighbouring elements */
        static constexpr uint32_t chunksPerTile = 32u;
        static constexpr uint32_t elemPerTile = chunksPerTile * T_elemPerChunk;

        /** index of every chunk, iterate it with onAcc::makeIdxMap() */
        constexpr auto getIdxRange() const
        {
            using Idx = typename T_Extents::value_type;
            Idx const numTiles = static_cast<Idx>((m_extents.back() + elemPerTile - 1u) / elemPerTile);
            return IdxRange{m_extents.rAssign(static_cast<Idx>(numTiles * chunksPerTile))};
        }

        /** engine and elements of a chunk */
        constexpr auto operator[](T_Extents const& chunk) const
        {
            using Idx = typename T_Extents::value_type;
            Idx const rowEnd = m_extents.back();
            Idx const lane = static_cast<Idx>(chunk.back() % chunksPerTile);
            Idx const tileBegin = static_cast<Idx>(chunk.back() / chunksPerTile * elemPerTile);
            // the chunk draws the numbers of the elements chunkBegin, ..., chunkBegin + T_elemPerChunk - 1
            Idx const chunkBegin = static_cast<Idx>(tileBegin + lane * T_elemPerChunk);
            Idx first;
            Idx last;
            Idx stride;
            if(rowEnd - tileBegin >= elemPerTile)
            {
                // full tile: element tileBegin + k * chunksPerTile + lane gets number k of the chunk
                first = static_cast<Idx>(tileBegin + lane);
                last = static_cast<Idx>(tileBegin + elemPerTile);
                stride = static_cast<Idx>(chunksPerTile);
            }
            else
            {
                // last tile of a row, not full: element i gets number i
                first = chunkBegin < rowEnd ? chunkBegin : rowEnd;
                Idx const chunkEnd = static_cast<Idx>(first + T_elemPerChunk);
                last = chunkEnd < rowEnd ? chunkEnd : rowEnd;
                stride = Idx{1};
            }
            auto const elements = IdxRange{
                chunk.rAssign(first),
                (chunk + T_Extents::fill(1u)).rAssign(last),
                T_Extents::fill(1u).rAssign(stride)};
            T_Engine engine = m_engine;
            auto const position
                = static_cast<uint64_t>(linearize(m_extents, chunk.rAssign(chunkBegin))) * T_callsPerElement;
            if(first != last && position != 0u)
                engine.discard(position);
            return EngineChunk<T_Engine, ALPAKA_TYPEOF(elements)>{engine, elements};
        }

        T_Engine m_engine;
        T_Extents m_extents;
    };

    /** Split a data range into chunks that draw from one engine without skipping or repeating a number
     *
     * Every chunk draws T_elemPerChunk consecutive values from its own copy of \a engine, positioned with discard().
     * Along the fastest dimension, 32 chunks form a tile of 32 * T_elemPerChunk elements: chunk c of the tile draws
     * the values of the numbers c * T_elemPerChunk, ... of the tile and writes them to the elements c, c + 32, ... of
     * the tile, so neighbouring workers write neighbouring elements (coalesced stores on GPUs). In the last tile of a
     * row, if it is not full, element i gets number i.
     * The values depend only on the engine, its position and T_elemPerChunk, not on the number of workers or the
     * accelerator. A number is the value of T_callsPerElement engine calls, see T_Value.
     * A distribution that produces values in pairs (NormalReal) needs an even T_elemPerChunk and, in more than one
     * dimension, an even fastest extent.
     *
     * @code
     * auto const chunks = rand::getEngineChunk<float>(engine, out.getExtents());
     * for(auto chunk : onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, chunks.getIdxRange()))
     * {
     *     auto [chunkEngine, elements] = chunks[chunk];
     *     for(auto idx : onAcc::makeIdxMap(acc, onAcc::worker::thread, elements))
     *         out[idx] = distribution(chunkEngine);
     * }
     * @endcode
     *
     * @tparam T_Value what one element draws: the result type of the distribution, or e.g. Vec<float, 4> for four
     *         float values per element. sizeof(T_Value) bytes take one engine call per 4 or 8 bytes of the engine
     *         (one call of a vector engine), so a double from a 32 bit engine takes two calls.
     * @tparam T_elemPerChunk elements per chunk; the default 4 uses one Philox block per float chunk. Changing it
     *         changes the values.
     * @param engine the current position of the engine belongs to the first number
     * @param extents extents of the data range
     */
    template<typename T_Value, uint32_t T_elemPerChunk = 4u>
    constexpr auto getEngineChunk(
        concepts::UniformRandomEngine auto const& engine,
        alpaka::concepts::Vector auto const& extents)
    {
        static_assert(T_elemPerChunk != 0u, "a chunk needs at least one element");
        using Engine = ALPAKA_TYPEOF(engine);
        using Extents = typename ALPAKA_TYPEOF(extents)::UniVec;
        constexpr uint32_t bytesPerCall = distribution::internal::randomBytesPerCall<Engine>();
        constexpr uint32_t callsPerElement = (static_cast<uint32_t>(sizeof(T_Value)) + bytesPerCall - 1u)
                                             / bytesPerCall;
        return EngineChunks<Engine, Extents, T_elemPerChunk, callsPerElement>{engine, Extents{extents}};
    }
} // namespace alpaka::rand
