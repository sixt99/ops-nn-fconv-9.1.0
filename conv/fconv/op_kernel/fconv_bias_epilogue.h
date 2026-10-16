/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of this repository.
 */
#ifndef FCONV_BIAS_EPILOGUE_H
#define FCONV_BIAS_EPILOGUE_H

// N=1 NCDHW: each channel occupies one contiguous spatial plane.
// Direct-path planes and tile tails are multiples of 16 elements, so both
// DMA directions are 32-byte aligned. Workers own disjoint output chunks.
__aicore__ inline void FconvAddBiasAtEnd(
    AscendC::TPipe& pipe, const AscendC::GlobalTensor<float>& output,
    const AscendC::GlobalTensor<float>& bias, int64_t channels, int64_t spatial,
    int64_t worker, int64_t workers)
{
    constexpr uint32_t TILE = 4096;
    AscendC::TBuf<AscendC::TPosition::VECIN> buffer;
    pipe.InitBuffer(buffer, TILE * sizeof(float));
    auto values = buffer.Get<float>();
    const auto loaded = pipe.FetchEventID<AscendC::HardEvent::MTE2_V>();
    const auto added = pipe.FetchEventID<AscendC::HardEvent::V_MTE3>();
    const auto reusable = pipe.FetchEventID<AscendC::HardEvent::MTE3_MTE2>();
    const auto finished = pipe.FetchEventID<AscendC::HardEvent::MTE3_S>();
    const int64_t tilesPerChannel = (spatial + TILE - 1) / TILE;
    for (int64_t task = worker; task < channels * tilesPerChannel; task += workers) {
        const int64_t channel = task / tilesPerChannel;
        const int64_t begin = task % tilesPerChannel * TILE;
        const uint32_t count = static_cast<uint32_t>(spatial - begin < TILE ? spatial - begin : TILE);
        const int64_t offset = channel * spatial + begin;
        AscendC::DataCopy(values, output[offset], count);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loaded);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loaded);
        AscendC::Adds(values, values, bias.GetValue(channel), count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(added);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(added);
        AscendC::DataCopy(output[offset], values, count);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(reusable);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(reusable);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(finished);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(finished);
}
#endif
