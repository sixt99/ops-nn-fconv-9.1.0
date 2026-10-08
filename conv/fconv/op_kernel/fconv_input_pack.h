/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef FCONV_INPUT_PACK_H
#define FCONV_INPUT_PACK_H

#include "kernel_operator.h"

// NCDHW -> [N, C / C0, D, H, W, C0], preserving input bits.
//
// The packed representation is the nZ/NC1HWC0 organization consumed by
// the non-transposing B1 -> B2 LoadData path.  Each width step is exactly one
// 32-byte data block, so every kw offset remains legal for MTE1.
template <typename T>
class FconvInputPack {
public:
    __aicore__ inline uint64_t Run(AscendC::TPipe& pipe,
                                  AscendC::GlobalTensor<T> src,
                                  AscendC::GlobalTensor<T> dst,
                                  uint64_t batches, uint64_t channels, uint64_t spatial,
                                  uint32_t spatialTile)
    {
        src_ = src;
        dst_ = dst;
        batches_ = batches;
        channels_ = channels;
        spatial_ = spatial;
        spatialTile_ = spatialTile;
        spatialTiles_ = (spatial_ + spatialTile_ - 1) / spatialTile_;
        channelPairs_ = channels_ / CHANNELS_PER_TILE;

        const uint64_t tileCount = batches_ * channelPairs_ * spatialTiles_;
        const uint64_t worker = AscendC::GetBlockIdx();
        const uint64_t workers = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        if (worker >= tileCount) {
            return tileCount;
        }

        const uint32_t bufferElements = TRANSPOSE_ROWS * spatialTile_;
        pipe.InitBuffer(inputQueue_, 2, bufferElements * sizeof(T));
        pipe.InitBuffer(outputQueue_, 2, bufferElements * sizeof(T));

        CopyIn(GetTile(worker));
        for (uint64_t tileId = worker; tileId < tileCount; tileId += workers) {
            if (tileId + workers < tileCount) {
                CopyIn(GetTile(tileId + workers));
            }
            const Tile tile = GetTile(tileId);
            Compute(tile);
            CopyOut(tile);
        }

        // All packed GM writes must complete before the cross-core SyncAll.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(
            pipe.FetchEventID(AscendC::HardEvent::MTE3_S));
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(
            pipe.FetchEventID(AscendC::HardEvent::MTE3_S));
        return tileCount;
    }

private:
    static constexpr uint32_t CHANNELS_PER_BLOCK = 32 / sizeof(T);
    static constexpr uint32_t CHANNELS_PER_TILE = 16;
    static constexpr uint32_t TRANSPOSE_ROWS = 16;
    static constexpr uint32_t BLOCKS_PER_TILE = CHANNELS_PER_TILE / CHANNELS_PER_BLOCK;

    struct Tile {
        uint64_t batch;
        uint64_t channelPair;
        uint64_t spatialBase;
        uint32_t spatialCount;
        uint32_t spatialPitch;
    };

    __aicore__ inline Tile GetTile(uint64_t id) const
    {
        Tile tile{};
        const uint64_t spatialTileId = id % spatialTiles_;
        const uint64_t matrixId = id / spatialTiles_;
        tile.batch = matrixId / channelPairs_;
        tile.channelPair = matrixId % channelPairs_;
        tile.spatialBase = spatialTileId * spatialTile_;
        tile.spatialCount = static_cast<uint32_t>(
            spatial_ - tile.spatialBase < spatialTile_ ? spatial_ - tile.spatialBase : spatialTile_);
        tile.spatialPitch = (tile.spatialCount + CHANNELS_PER_BLOCK - 1u) /
            CHANNELS_PER_BLOCK * CHANNELS_PER_BLOCK;
        return tile;
    }

    __aicore__ inline void CopyIn(const Tile& tile)
    {
        auto input = inputQueue_.AllocTensor<T>();

        // Consume all 16 rows of TransDataTo5HD with real channels.
        const uint64_t srcOffset = tile.batch * channels_ * spatial_ +
            tile.channelPair * CHANNELS_PER_TILE * spatial_ + tile.spatialBase;
        if (spatial_ % CHANNELS_PER_BLOCK == 0 &&
            (spatial_ - tile.spatialCount) / CHANNELS_PER_BLOCK <= 65535u) {
            // Every channel row and tile boundary is 32-byte aligned.
            AscendC::DataCopyParams copy{};
            copy.blockCount = CHANNELS_PER_TILE;
            copy.blockLen = static_cast<uint16_t>(tile.spatialCount / CHANNELS_PER_BLOCK);
            copy.srcStride = static_cast<uint16_t>((spatial_ - tile.spatialCount) / CHANNELS_PER_BLOCK);
            copy.dstStride = 0;
            AscendC::DataCopy(input, src_[srcOffset], copy);
        } else {
            AscendC::DataCopyExtParams copy{};
            copy.blockCount = CHANNELS_PER_TILE;
            copy.blockLen = tile.spatialCount * sizeof(T);
            copy.srcStride = static_cast<uint32_t>((spatial_ - tile.spatialCount) * sizeof(T));
            copy.dstStride = 0;
            copy.rsv = 0;
            AscendC::DataCopyPadExtParams<T> pad{};
            pad.isPad = true;
            pad.rightPadding = static_cast<uint8_t>(tile.spatialPitch - tile.spatialCount);
            pad.paddingValue = static_cast<T>(0);
            AscendC::DataCopyPad(input, src_[srcOffset], copy, pad);
        }
        inputQueue_.EnQue(input);
    }

    __aicore__ inline void Compute(const Tile& tile)
    {
        auto input = inputQueue_.DeQue<T>();
        auto output = outputQueue_.AllocTensor<T>();

        AscendC::TransDataTo5HDParams transpose{};
        transpose.repeatTimes = static_cast<uint8_t>(tile.spatialPitch / CHANNELS_PER_BLOCK);
        transpose.srcRepStride = transpose.repeatTimes == 1 ? 0 : 1;
        transpose.dstRepStride = transpose.repeatTimes == 1 ? 0 : CHANNELS_PER_BLOCK;

        uint64_t srcList[TRANSPOSE_ROWS];
        uint64_t dstList[TRANSPOSE_ROWS];
        const uint64_t inputBase = (uint64_t)input.GetPhyAddr();
        const uint64_t outputBase = (uint64_t)output.GetPhyAddr();
        for (uint32_t i = 0; i < TRANSPOSE_ROWS; ++i) {
            srcList[i] = inputBase + i * tile.spatialPitch * sizeof(T);
            // FP32 emits two C0=8 blocks; FP16/BF16 emit one C0=16 block.
            dstList[i] = outputBase +
                ((i % BLOCKS_PER_TILE) * tile.spatialPitch + i / BLOCKS_PER_TILE) *
                CHANNELS_PER_BLOCK * sizeof(T);
        }
        // A2 TransDataTo5HD does not expose BF16, but its half form is a
        // bit-preserving 16-bit shuffle and therefore also handles BF16 data.
        if constexpr (sizeof(T) == sizeof(float)) {
            AscendC::TransDataTo5HD<float>(dstList, srcList, transpose);
        } else {
            AscendC::TransDataTo5HD<half>(dstList, srcList, transpose);
        }

        outputQueue_.EnQue(output);
        inputQueue_.FreeTensor(input);
    }

    __aicore__ inline void CopyOut(const Tile& tile)
    {
        auto output = outputQueue_.DeQue<T>();
        AscendC::DataCopyParams copy{};
        copy.blockLen = static_cast<uint16_t>(tile.spatialCount); // One block per spatial position.
        copy.srcStride = static_cast<uint16_t>(tile.spatialPitch - tile.spatialCount);

        const uint64_t firstBlock = tile.channelPair * BLOCKS_PER_TILE;
        const uint64_t dstOffset =
            (tile.batch * (channels_ / CHANNELS_PER_BLOCK) + firstBlock) * spatial_ * CHANNELS_PER_BLOCK +
            tile.spatialBase * CHANNELS_PER_BLOCK;
        const uint64_t dstGap = spatial_ - tile.spatialCount;
        if (dstGap <= 65535u) {
            copy.blockCount = BLOCKS_PER_TILE;
            copy.dstStride = static_cast<uint16_t>(dstGap);
            AscendC::DataCopy(dst_[dstOffset], output, copy);
        } else {
            // DataCopyParams has a 16-bit stride. Preserve support for very
            // large input planes with two otherwise-contiguous transfers.
            copy.blockCount = 1;
            copy.dstStride = 0;
            for (uint32_t block = 0; block < BLOCKS_PER_TILE; ++block) {
                AscendC::DataCopy(dst_[dstOffset + block * spatial_ * CHANNELS_PER_BLOCK],
                                  output[block * tile.spatialPitch * CHANNELS_PER_BLOCK], copy);
            }
        }
        outputQueue_.FreeTensor(output);
    }

    AscendC::TQue<AscendC::TPosition::VECIN, 2> inputQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> outputQueue_;
    AscendC::GlobalTensor<T> src_;
    AscendC::GlobalTensor<T> dst_;
    uint64_t batches_ = 0;
    uint64_t channels_ = 0;
    uint64_t spatial_ = 0;
    uint64_t spatialTiles_ = 0;
    uint64_t channelPairs_ = 0;
    uint32_t spatialTile_ = 0;
};

#endif
