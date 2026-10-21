/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#ifndef FCONV_WEIGHT_GATHER_H
#define FCONV_WEIGHT_GATHER_H

#include "kernel_operator.h"
#include <type_traits>

// [Cout * Cin, taps] -> [taps, Cout * Cin], preserving all input bits.
// Unlike the vnchwconv path, this reads a whole contiguous channel tile in
// one DMA block. Gather directly produces tap-major rows: no per-channel
// padding, intermediate padded matrix, or second vector transpose is needed.
// The caller restricts this path to 16/32-bit inputs and a short, complete filter.
template <typename T>
class FconvWeightGather {
public:
    __aicore__ inline void Run(AscendC::TPipe& pipe, AscendC::GlobalTensor<T> src,
                              AscendC::GlobalTensor<T> dst, uint64_t channels,
                              uint32_t taps, uint32_t channelTile, uint64_t precedingTasks,
                              bool fullOffsetTable = false)
    {
        static_assert(sizeof(T) == 2 || sizeof(T) == 4, "Bulk weight gather requires 16/32-bit storage");
        using GatherT = std::conditional_t<sizeof(T) == 2, half, uint32_t>;
        constexpr uint32_t ELEMENTS_PER_BLOCK = 32 / sizeof(T);
        src_ = src;
        dst_ = dst;
        channels_ = channels;
        taps_ = taps;
        channelTile_ = channelTile;
        const uint64_t tasks = (channels + channelTile - 1) / channelTile;
        const uint64_t workers = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        const uint64_t first = (AscendC::GetBlockIdx() + workers - precedingTasks % workers) % workers;
        if (first >= tasks) {
            return;
        }

        // channelTile is a multiple of 16. Every input buffer, tap row, and
        // offset buffer is consequently 32-byte aligned, even for odd taps.
        const uint32_t bytes = channelTile * taps * sizeof(T);
        pipe.InitBuffer(inputQueue_, 2, bytes);
        pipe.InitBuffer(outputQueue_, 2, bytes);
        pipe.InitBuffer(offsetBuffer_, channelTile * (fullOffsetTable ? taps : 1u) * sizeof(uint32_t));
        // Start the first long DMA before constructing the reusable offsets.
        CopyIn(first);
        auto offsets = offsetBuffer_.template Get<int32_t>();
        AscendC::CreateVecIndex(offsets, static_cast<int32_t>(0), channelTile);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(offsets, offsets, static_cast<int32_t>(taps * sizeof(T)), channelTile);
        AscendC::PipeBarrier<PIPE_V>();
        if (fullOffsetTable) {
            for (uint32_t tap = 1; tap < taps; ++tap) {
                AscendC::Adds(offsets[tap * channelTile], offsets,
                              static_cast<int32_t>(tap * sizeof(T)), channelTile);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        for (uint64_t task = first; task < tasks; task += workers) {
            if (task + workers < tasks) {
                CopyIn(task + workers);
            }
            const uint64_t base = task * channelTile;
            const uint32_t count = static_cast<uint32_t>(
                channels - base < channelTile ? channels - base : channelTile);
            const uint32_t pitch = (count + ELEMENTS_PER_BLOCK - 1u) /
                ELEMENTS_PER_BLOCK * ELEMENTS_PER_BLOCK;
            auto input = inputQueue_.template DeQue<T>();
            auto output = outputQueue_.template AllocTensor<T>();
            auto byteOffsets = offsets.template ReinterpretCast<uint32_t>();
            if (fullOffsetTable && count == channelTile) {
                // One Gather call per tile instead of one per tap. This uses
                // more UB for offsets; benchmark both variants on the target.
                AscendC::Gather(output.template ReinterpretCast<GatherT>(),
                                input.template ReinterpretCast<GatherT>(), byteOffsets,
                                static_cast<uint32_t>(0), count * taps);
            } else {
                for (uint32_t tap = 0; tap < taps; ++tap) {
                    // GatherT is a storage view: no floating-point arithmetic,
                    // so FP32/BF16 NaNs and signed zeros retain their bits.
                    AscendC::Gather(output[tap * pitch].template ReinterpretCast<GatherT>(),
                                    input.template ReinterpretCast<GatherT>(), byteOffsets,
                                    tap * sizeof(T), count);
                }
            }
            outputQueue_.EnQue(output);
            inputQueue_.FreeTensor(input);
            auto ready = outputQueue_.template DeQue<T>();
            AscendC::DataCopyExtParams copy{};
            copy.blockCount = static_cast<uint16_t>(taps);
            copy.blockLen = count * sizeof(T);
            copy.srcStride = 0; // DMA rounds each UB row to 32 bytes (pitch).
            copy.dstStride = static_cast<uint32_t>((channels - count) * sizeof(T));
            AscendC::DataCopyPad(dst_[base], ready, copy);
            outputQueue_.FreeTensor(ready);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(
            pipe.FetchEventID(AscendC::HardEvent::MTE3_S));
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(
            pipe.FetchEventID(AscendC::HardEvent::MTE3_S));
    }

private:
    __aicore__ inline void CopyIn(uint64_t task)
    {
        const uint64_t base = task * channelTile_;
        const uint32_t count = static_cast<uint32_t>(
            channels_ - base < channelTile_ ? channels_ - base : channelTile_);
        auto input = inputQueue_.template AllocTensor<T>();
        AscendC::DataCopyExtParams copy{};
        copy.blockCount = 1;
        copy.blockLen = count * taps_ * sizeof(T);
        AscendC::DataCopyPadExtParams<T> pad{};
        // Whole 16-channel tiles are aligned; a short final tile is rounded
        // within the allocated buffer by DataCopyPad. Gather reads valid data only.
        AscendC::DataCopyPad(input, src_[base * taps_], copy, pad);
        inputQueue_.EnQue(input);
    }

    AscendC::TQue<AscendC::TPosition::VECIN, 2> inputQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> outputQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> offsetBuffer_;
    AscendC::GlobalTensor<T> src_;
    AscendC::GlobalTensor<T> dst_;
    uint64_t channels_ = 0;
    uint32_t taps_ = 0;
    uint32_t channelTile_ = 0;
};
#endif
