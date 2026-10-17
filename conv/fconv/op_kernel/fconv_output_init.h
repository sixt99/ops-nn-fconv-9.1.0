/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of this repository.
 */
#ifndef FCONV_OUTPUT_INIT_H
#define FCONV_OUTPUT_INIT_H

#include <type_traits>

// Initialize GM before any atomic convolution writes. No output read is needed.
// N=1 NCDHW: each channel occupies one contiguous spatial plane.
// Direct-path planes and tile tails are multiples of 16 elements, so
// DMA stores are 32-byte aligned. Workers own disjoint output chunks.
template <typename OutputT, typename BiasT>
__aicore__ inline void FconvInitOutputBias(
    const AscendC::LocalTensor<OutputT>& values, const AscendC::GlobalTensor<OutputT>& output,
    const AscendC::GlobalTensor<BiasT>& bias, int64_t channels, int64_t spatial,
    int64_t worker, int64_t workers)
{
    constexpr uint32_t TILE = 4096;
    constexpr int32_t eventId = 0;
    const int64_t tilesPerChannel = (spatial + TILE - 1) / TILE;
    for (int64_t task = worker; task < channels * tilesPerChannel; task += workers) {
        const int64_t channel = task / tilesPerChannel;
        const int64_t begin = task % tilesPerChannel * TILE;
        const uint32_t count = static_cast<uint32_t>(spatial - begin < TILE ? spatial - begin : TILE);
        const int64_t offset = channel * spatial + begin;
        // Match the output dtype before subsequent atomic convolution updates.
        if constexpr (std::is_same<OutputT, BiasT>::value) {
            // Matching bias/output types: broadcast directly without conversion.
            AscendC::Duplicate(values, bias.GetValue(channel), count);
        } else if constexpr (std::is_same<OutputT, bfloat16_t>::value) {
            // Bisheng does not support a C++ float-to-BF16 scalar cast on 910B.
            AscendC::Duplicate(values, AscendC::Cast(bias.GetValue(channel)), count);
        } else {
            AscendC::Duplicate(values, static_cast<OutputT>(bias.GetValue(channel)), count);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventId);
        AscendC::DataCopy(output[offset], values, count);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventId);
    }
}

// Choose pointer width from the validated runtime descriptor. Optional-input
// compiler macros must never decide how the supplied bias allocation is read.
template <typename OutputT>
__aicore__ inline void FconvInitOutputBiasFromStorage(
    const AscendC::LocalTensor<OutputT>& values, const AscendC::GlobalTensor<OutputT>& output,
    GM_ADDR biasAddress, bool biasIsFp32, int64_t channels, int64_t spatial,
    int64_t worker, int64_t workers)
{
    if (biasIsFp32) {
        AscendC::GlobalTensor<float> bias;
        bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(biasAddress), channels);
        FconvInitOutputBias(values, output, bias, channels, spatial, worker, workers);
    } else {
        AscendC::GlobalTensor<OutputT> bias;
        bias.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT*>(biasAddress), channels);
        FconvInitOutputBias(values, output, bias, channels, spatial, worker, workers);
    }
}
#endif
