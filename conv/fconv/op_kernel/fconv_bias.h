/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of this repository.
 */

#ifndef FCONV_BIAS_H
#define FCONV_BIAS_H

// One NZ column-fractal: each output-channel bias repeated over 16 positions.
// This is only 8 KiB for the largest (128-channel) tile, entirely in L1.
__aicore__ inline void FconvLoadBias(
    const AscendC::GlobalTensor<float>& bias, const AscendC::LocalTensor<float>& tile,
    int64_t channelBase, uint32_t channels)
{
    // The previous user may still be copying this L1 tile into L0C.
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t row = 0; row < (channels + 15) / 16 * 16; ++row) {
        AscendC::InitConstValue(tile[row * 16],
            AscendC::InitConstValueParams<float>{1, 2, 0, row < channels ? bias.GetValue(channelBase + row) : 0.0f});
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void FconvSeedBias(
    const AscendC::LocalTensor<float>& accumulator, const AscendC::LocalTensor<float>& tile,
    uint32_t channels, uint32_t columns)
{
    // Order prior Cube/Fixpipe users before MTE1 overwrites the accumulator.
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t column = 0; column < columns; column += 16) {
        AscendC::DataCopy(accumulator[column * channels], tile,
            AscendC::DataCopyParams{1, static_cast<uint16_t>(channels * 2), 0, 0},
            AscendC::DataCopyEnhancedParams{});
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
