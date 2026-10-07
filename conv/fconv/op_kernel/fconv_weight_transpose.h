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

// [Cout * Cin, taps] -> [taps, Cout * Cin], preserving FP32 bits.
// AIV only. Four UB buffers sized by host tiling; no scalar GM accesses or arithmetic on weights.
class FconvWeightTranspose {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe,
                              AscendC::GlobalTensor<float> src,
                              AscendC::GlobalTensor<float> dst,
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
        pipe.InitBuffer(inputQueue_, 2, channelTile_ * tapTile_ * sizeof(float));
        pipe.InitBuffer(outputQueue_, 2, channelTile_ * tapTile_ * sizeof(float));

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
        tile.tapPitch = (tile.taps + 7u) / 8u * 8u;
        return tile;
    }

    __aicore__ inline void CopyIn(const Tile& tile)
    {
        auto input = inputQueue_.AllocTensor<float>();
        if (tile.channels != tile.channelPitch) {
            // The transpose reads groups of 16 rows; initialize only the missing rows.
            AscendC::Duplicate(input[tile.channels * tile.tapPitch], 0.0f,
                              (tile.channelPitch - tile.channels) * tile.tapPitch);
        }
        AscendC::DataCopyExtParams copy{};
        copy.blockCount = static_cast<uint16_t>(tile.channels);
        copy.blockLen = tile.taps * sizeof(float);
        copy.srcStride = static_cast<uint32_t>((taps_ - tile.taps) * sizeof(float));
        AscendC::DataCopyPadExtParams<float> pad{};
        pad.isPad = true;
        pad.rightPadding = static_cast<uint8_t>(tile.tapPitch - tile.taps);
        pad.paddingValue = 0.0f;
        AscendC::DataCopyPad(input, src_[tile.channelBase * taps_ + tile.tapBase], copy, pad);
        inputQueue_.EnQue(input);
    }

    __aicore__ inline void Compute(const Tile& tile)
    {
        auto input = inputQueue_.DeQue<float>();
        auto output = outputQueue_.AllocTensor<float>();
        const uint32_t channelGroups = tile.channelPitch / 16;
        const uint32_t tapGroups = tile.tapPitch / 8;
        // Repeat across channels for short filters: e.g. 368x32 needs four
        // instructions instead of 23. Retain the tap-repeat path for tall
        // filters/tails, and conservatively keep the new source stride <=255.
        const bool repeatChannels = tapGroups < channelGroups && 2 * tile.tapPitch <= 255;
        const uint32_t calls = repeatChannels ? tapGroups : channelGroups;
        AscendC::TransDataTo5HDParams transpose{};
        transpose.repeatTimes = static_cast<uint8_t>(repeatChannels ? channelGroups : tapGroups);
        // A single repeat must use zero strides on this instruction.
        transpose.srcRepStride = transpose.repeatTimes == 1 ? 0 :
            (repeatChannels ? 2 * tile.tapPitch : 1);
        transpose.dstRepStride = transpose.repeatTimes == 1 ? 0 :
            (repeatChannels ? 2 : tile.channelPitch);

        // Build the address lists once per tile, then advance them arithmetically.
        uint64_t srcList[16];
        uint64_t dstList[16];
        const uint64_t inputBase = (uint64_t)input.GetPhyAddr();
        const uint64_t outputBase = (uint64_t)output.GetPhyAddr();
        for (uint32_t i = 0; i < 16; ++i) {
            srcList[i] = inputBase + i * tile.tapPitch * sizeof(float);
            // FP32 emits two 32-byte blocks per output row.
            dstList[i] = outputBase + ((i / 2) * tile.channelPitch + (i % 2) * 8) * sizeof(float);
        }
        const uint64_t srcStep = (repeatChannels ? 8 : 16 * tile.tapPitch) * sizeof(float);
        const uint64_t dstStep = (repeatChannels ? 8 * tile.channelPitch : 16) * sizeof(float);
        for (uint32_t call = 0; call < calls; ++call) {
            AscendC::TransDataTo5HD<float>(dstList, srcList, transpose);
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
        auto output = outputQueue_.DeQue<float>();
        AscendC::DataCopyExtParams copy{};
        copy.blockCount = static_cast<uint16_t>(tile.taps);
        copy.blockLen = tile.channels * sizeof(float);
        copy.srcStride = (tile.channelPitch - (tile.channels + 7u) / 8u * 8u) / 8u;
        copy.dstStride = static_cast<uint32_t>((channels_ - tile.channels) * sizeof(float));
        AscendC::DataCopyPad(dst_[tile.tapBase * channels_ + tile.channelBase], output, copy);
        outputQueue_.FreeTensor(output);
    }

    AscendC::TQue<AscendC::TPosition::VECIN, 2> inputQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> outputQueue_;
    AscendC::GlobalTensor<float> src_;
    AscendC::GlobalTensor<float> dst_;
    uint64_t channels_ = 0;
    uint64_t taps_ = 0;
    uint64_t tapTiles_ = 0;
    uint32_t tapTile_ = 0;
    uint32_t channelTile_ = 0;
};

#endif
