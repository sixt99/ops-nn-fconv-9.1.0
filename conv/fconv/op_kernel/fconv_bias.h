/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of this repository.
 */

#ifndef FCONV_BIAS_H
#define FCONV_BIAS_H

#include <type_traits>

template <typename T>
__aicore__ inline T FconvBiasConstant(float value)
{
    if constexpr (std::is_same<T, bfloat16_t>::value) {
        return AscendC::Cast(value);
    } else {
        return static_cast<T>(value);
    }
}

// Pointwise bias remains in its storage dtype. A matrix with bias in
// column zero times a matrix of ones seeds FP32 L0C exactly once per output.
// K is one 32-byte block: 8 for FP32, 16 for FP16/BF16.
template <typename BiasT>
__aicore__ inline void FconvLoadBias(
    const AscendC::GlobalTensor<BiasT>& bias, const AscendC::LocalTensor<BiasT>& tile,
    int64_t channelBase, uint32_t channels)
{
    AscendC::PipeBarrier<PIPE_ALL>();
    const uint32_t alignedM = (channels + 15) / 16 * 16;
    AscendC::InitConstValue(tile,
        AscendC::InitConstValueParams<BiasT>{1, static_cast<uint16_t>(alignedM), 0, FconvBiasConstant<BiasT>(0.0f)});
    AscendC::PipeBarrier<PIPE_MTE2>();
    AscendC::Nd2NzParams copy{};
    copy.ndNum = 1;
    copy.nValue = channels;
    copy.dValue = 1;
    copy.srcDValue = 1;
    copy.dstNzC0Stride = alignedM;
    copy.dstNzNStride = 1;
    copy.dstNzMatrixStride = 1;
    AscendC::DataCopy(tile, bias[channelBase], copy);
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename BiasT>
__aicore__ inline void FconvSeedBias(
    AscendC::TPipe& pipe, const AscendC::LocalTensor<float>& accumulator, const AscendC::LocalTensor<BiasT>& tile,
    const AscendC::LocalTensor<BiasT>& biasA, const AscendC::LocalTensor<BiasT>& biasB,
    uint32_t channels, uint32_t columns, bool restoreHf32)
{
    // Fetch unused event IDs; every set/wait is consumed within this call.
    const auto cubeDone = pipe.FetchEventID<AscendC::HardEvent::M_S>();
    const auto operandsReady = pipe.FetchEventID<AscendC::HardEvent::MTE1_M>();
    // The caller orders the previous Fixpipe user before Cube. Wait for Cube
    // before borrowing its L0 operands or changing the scalar HF32 control.
    AscendC::SetFlag<AscendC::HardEvent::M_S>(cubeDone);
    AscendC::WaitFlag<AscendC::HardEvent::M_S>(cubeDone);
    AscendC::LoadData2DParams load{};
    load.repeatTimes = channels / 16;
    load.srcStride = 1;
    AscendC::LoadData(biasA, tile, load);
    AscendC::InitConstValue(biasB,
        AscendC::InitConstValueParams<BiasT>{1, static_cast<uint16_t>(columns / 16), 0, FconvBiasConstant<BiasT>(1.0f)});
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(operandsReady);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(operandsReady);
    // Preserve all FP32 bias mantissa bits, including for FP16/BF16 inputs.
    AscendC::SetHF32Mode(false);
    AscendC::MmadParams mm{};
    mm.m = channels;
    mm.n = columns;
    mm.k = 32 / sizeof(BiasT);
    mm.cmatrixInitVal = true;
    AscendC::Mmad(accumulator, biasA, biasB, mm);
    // Only Cube must finish before restoring HF32 and reusing L0A/L0B.
    // MTE2 and unrelated Fixpipe work can continue throughout initialization.
    AscendC::SetFlag<AscendC::HardEvent::M_S>(cubeDone);
    AscendC::WaitFlag<AscendC::HardEvent::M_S>(cubeDone);
    AscendC::SetHF32Mode(restoreHf32);
}
#endif
