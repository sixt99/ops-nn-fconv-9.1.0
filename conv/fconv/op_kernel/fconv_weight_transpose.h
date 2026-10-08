/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FCONV_WEIGHT_TRANSPOSE_H
#define FCONV_WEIGHT_TRANSPOSE_H

#include "kernel_operator.h"

// [Cout * Cin, taps] -> [taps, Cout * Cin], preserving input bits.
// AIV only. Four UB buffers sized by host tiling; no scalar GM accesses or arithmetic on weights.
template <typename T>
class FconvWeightTranspose {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe,
                              AscendC::GlobalTensor<T> src,
                              AscendC::GlobalTensor<T> dst,
                              uint64_t channels, uint64_t taps, uint32_t tapTile, uint32_t channelTile,
                              uint64_t precedingTasks)
    {
        src_ = src;
        dst_ = dst;
        channels_ = channels;
        taps_ = taps;
        tapTile_ = tapTile;
        channelTile_ = channelTile;
        tapTiles_ = (taps + tapTile_ - 1) / tapTile_;
        const uint64_t tileCount = ((channels + channelTile_ - 1) / channelTile_) * tapTiles_;
        // AIV IDs already include the subblock: [0, 2 * blockDim) for 1:2.
        const uint64_t worker = AscendC::GetBlockIdx();
        const uint64_t workers = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        // Treat the input-pack and weight-transpose tiles as one contiguous
        // task range. This assigns the weight tail to the AIVs that received
        // fewer input tiles instead of restarting distribution at AIV 0.
        const uint64_t firstTile =
            (worker + workers - precedingTasks % workers) % workers;
        if (firstTile >= tileCount) {
            return;
        }
        pipe.InitBuffer(inputQueue_, 2, channelTile_ * tapTile_ * sizeof(T));
        pipe.InitBuffer(outputQueue_, 2, channelTile_ * tapTile_ * sizeof(T));

        CopyIn(GetTile(firstTile));
        for (uint64_t tileId = firstTile; tileId < tileCount; tileId += workers) {
            // Issue the next MTE2 load before processing the current tile.
            if (tileId + workers < tileCount) {
                CopyIn(GetTile(tileId + workers));
            }
            const Tile tile = GetTile(tileId);
            Compute(tile);
            CopyOut(tile);
        }
        // All workspace writes must complete before the caller's cross-core SyncAll.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(pipe.FetchEventID(AscendC::HardEvent::MTE3_S));
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(pipe.FetchEventID(AscendC::HardEvent::MTE3_S));
    }

private:
    static constexpr uint32_t C0 = 32 / sizeof(T);
    static constexpr uint32_t BLOCKS_PER_TRANSPOSE = 16 / C0;

    struct Tile {
        uint64_t channelBase;
        uint64_t tapBase;
        uint32_t channels;
        uint32_t taps;
        uint32_t channelPitch;
        uint32_t tapPitch;
    };

    __aicore__ inline Tile GetTile(uint64_t id) const
    {
        Tile tile{};
        tile.channelBase = (id / tapTiles_) * channelTile_;
        tile.tapBase = (id % tapTiles_) * tapTile_;
        tile.channels = static_cast<uint32_t>(channels_ - tile.channelBase < channelTile_ ?
            channels_ - tile.channelBase : channelTile_);
        tile.taps = static_cast<uint32_t>(taps_ - tile.tapBase < tapTile_ ?
            taps_ - tile.tapBase : tapTile_);
        tile.channelPitch = (tile.channels + 15u) / 16u * 16u;
        tile.tapPitch = (tile.taps + C0 - 1u) / C0 * C0;
        return tile;
    }

    __aicore__ inline void CopyIn(const Tile& tile)
    {
        auto input = inputQueue_.AllocTensor<T>();
        if (tile.channels != tile.channelPitch) {
            // The transpose reads groups of 16 rows; initialize only the missing rows.
            if constexpr (sizeof(T) == sizeof(float)) {
                AscendC::Duplicate(input[tile.channels * tile.tapPitch], 0.0f,
                                  (tile.channelPitch - tile.channels) * tile.tapPitch);
            } else {
                AscendC::Duplicate(input[tile.channels * tile.tapPitch].template ReinterpretCast<half>(),
                                  static_cast<half>(0), (tile.channelPitch - tile.channels) * tile.tapPitch);
            }
        }
        AscendC::DataCopyExtParams copy{};
        copy.blockCount = static_cast<uint16_t>(tile.channels);
        copy.blockLen = tile.taps * sizeof(T);
        copy.srcStride = static_cast<uint32_t>((taps_ - tile.taps) * sizeof(T));
        AscendC::DataCopyPadExtParams<T> pad{};
        pad.isPad = true;
        pad.rightPadding = static_cast<uint8_t>(tile.tapPitch - tile.taps);
        pad.paddingValue = static_cast<T>(0);
        AscendC::DataCopyPad(input, src_[tile.channelBase * taps_ + tile.tapBase], copy, pad);
        inputQueue_.EnQue(input);
    }

    __aicore__ inline void Compute(const Tile& tile)
    {
        auto input = inputQueue_.DeQue<T>();
        auto output = outputQueue_.AllocTensor<T>();
        const uint32_t channelGroups = tile.channelPitch / 16;
        const uint32_t tapGroups = tile.tapPitch / C0;
        // Repeat across channels for short filters: e.g. 368x32 needs four
        // instructions instead of 23. Retain the tap-repeat path for tall
        // filters/tails, and conservatively keep the new source stride <=255.
        const bool repeatChannels =
            tapGroups < channelGroups && BLOCKS_PER_TRANSPOSE * tile.tapPitch <= 255;
        const uint32_t calls = repeatChannels ? tapGroups : channelGroups;
        AscendC::TransDataTo5HDParams transpose{};
        transpose.repeatTimes = static_cast<uint8_t>(repeatChannels ? channelGroups : tapGroups);
        // A single repeat must use zero strides on this instruction.
        transpose.srcRepStride = transpose.repeatTimes == 1 ? 0 :
            (repeatChannels ? BLOCKS_PER_TRANSPOSE * tile.tapPitch : 1);
        transpose.dstRepStride = transpose.repeatTimes == 1 ? 0 :
            (repeatChannels ? BLOCKS_PER_TRANSPOSE : tile.channelPitch);

        // Build the address lists once per tile, then advance them arithmetically.
        uint64_t srcList[16];
        uint64_t dstList[16];
        const uint64_t inputBase = (uint64_t)input.GetPhyAddr();
        const uint64_t outputBase = (uint64_t)output.GetPhyAddr();
        for (uint32_t i = 0; i < 16; ++i) {
            srcList[i] = inputBase + i * tile.tapPitch * sizeof(T);
            dstList[i] = outputBase +
                ((i / BLOCKS_PER_TRANSPOSE) * tile.channelPitch +
                 (i % BLOCKS_PER_TRANSPOSE) * C0) * sizeof(T);
        }
        const uint64_t srcStep = (repeatChannels ? C0 : 16 * tile.tapPitch) * sizeof(T);
        const uint64_t dstStep = (repeatChannels ? C0 * tile.channelPitch : 16) * sizeof(T);
        for (uint32_t call = 0; call < calls; ++call) {
            if constexpr (sizeof(T) == sizeof(float)) {
                AscendC::TransDataTo5HD<float>(dstList, srcList, transpose);
            } else {
                AscendC::TransDataTo5HD<half>(dstList, srcList, transpose);
            }
            if (call + 1 < calls) {
                for (uint32_t i = 0; i < 16; ++i) {
                    srcList[i] += srcStep;
                    dstList[i] += dstStep;
                }
            }
        }
        outputQueue_.EnQue(output);
        inputQueue_.FreeTensor(input);
    }

    __aicore__ inline void CopyOut(const Tile& tile)
    {
        auto output = outputQueue_.DeQue<T>();
        AscendC::DataCopyExtParams copy{};
        copy.blockCount = static_cast<uint16_t>(tile.taps);
        copy.blockLen = tile.channels * sizeof(T);
        copy.srcStride =
            (tile.channelPitch - (tile.channels + C0 - 1u) / C0 * C0) / C0;
        copy.dstStride = static_cast<uint32_t>((channels_ - tile.channels) * sizeof(T));
        AscendC::DataCopyPad(dst_[tile.tapBase * channels_ + tile.channelBase], output, copy);
        outputQueue_.FreeTensor(output);
    }

    AscendC::TQue<AscendC::TPosition::VECIN, 2> inputQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> outputQueue_;
    AscendC::GlobalTensor<T> src_;
    AscendC::GlobalTensor<T> dst_;
    uint64_t channels_ = 0;
    uint64_t taps_ = 0;
    uint64_t tapTiles_ = 0;
    uint32_t tapTile_ = 0;
    uint32_t channelTile_ = 0;
};

#endif
