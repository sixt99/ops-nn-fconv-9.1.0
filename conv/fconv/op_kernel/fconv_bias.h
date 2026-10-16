/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of this repository.
 */

#ifndef FCONV_BIAS_H
#define FCONV_BIAS_H

// Conv3DV2's pointwise bias path: an FP32 M x 8 matrix with bias in
// column zero, multiplied by an 8 x N matrix of ones, initializes L0C.
// The remaining seven columns are zero, so bias is added exactly once.
__aicore__ inline void FconvLoadBias(
    const AscendC::GlobalTensor<float>& bias, const AscendC::LocalTensor<float>& tile,
    int64_t channelBase, uint32_t channels)
{
    AscendC::PipeBarrier<PIPE_ALL>();
    const uint32_t alignedM = (channels + 15) / 16 * 16;
    AscendC::InitConstValue(tile,
        AscendC::InitConstValueParams<float>{1, static_cast<uint16_t>(alignedM), 0, 0.0f});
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

__aicore__ inline void FconvSeedBias(
    AscendC::TPipe& pipe, const AscendC::LocalTensor<float>& accumulator, const AscendC::LocalTensor<float>& tile,
    const AscendC::LocalTensor<float>& biasA, const AscendC::LocalTensor<float>& biasB,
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
        AscendC::InitConstValueParams<float>{1, static_cast<uint16_t>(columns / 16), 0, 1.0f});
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(operandsReady);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(operandsReady);
    // Preserve all FP32 bias mantissa bits, including for FP16/BF16 inputs.
    AscendC::SetHF32Mode(false);
    AscendC::MmadParams mm{};
    mm.m = channels;
    mm.n = columns;
    mm.k = 8;
    mm.cmatrixInitVal = true;
    AscendC::Mmad(accumulator, biasA, biasB, mm);
    // Only Cube must finish before restoring HF32 and reusing L0A/L0B.
    // MTE2 and unrelated Fixpipe work can continue throughout initialization.
    AscendC::SetFlag<AscendC::HardEvent::M_S>(cubeDone);
    AscendC::WaitFlag<AscendC::HardEvent::M_S>(cubeDone);
    AscendC::SetHF32Mode(restoreHf32);
}
#endif
