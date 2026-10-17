/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of this repository.
 */
#ifndef FCONV_POINTWISE_BIAS_H
#define FCONV_POINTWISE_BIAS_H

// FCONV_BIAS_MM_CFG and the Ascend C Matmul interfaces are supplied by fconv.cpp.
template <typename InputT, typename WeightT, typename OutputT, typename BiasT>
__aicore__ inline void FconvPointwiseWithBias(
    GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
    const AscendC::tiling::TCubeTiling* mmTiling)
{
    AscendC::GlobalTensor<BiasT> biasGm;
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ BiasT*>(bias), mmTiling->M);
    // One base tile per call permits accumulation into caller-owned L0C.
    AscendC::TPipe biasPipe;
    AscendC::TBuf<AscendC::TPosition::A1> biasBuffer;
    biasPipe.InitBuffer(biasBuffer, 4096);
    auto biasTile = biasBuffer.Get<BiasT>();
    AscendC::LocalMemAllocator<AscendC::Hardware::L0C> cAllocator;
    auto cTile = cAllocator.Alloc<AscendC::TPosition::CO1, float>(mmTiling->baseM * mmTiling->baseN);
    AscendC::LocalMemAllocator<AscendC::Hardware::L0A> biasAAllocator;
    AscendC::LocalMemAllocator<AscendC::Hardware::L0B> biasBAllocator;
    auto biasA = biasAAllocator.Alloc<AscendC::TPosition::A2, BiasT>(mmTiling->baseM * (32 / sizeof(BiasT)));
    auto biasB = biasBAllocator.Alloc<AscendC::TPosition::B2, BiasT>(mmTiling->baseN * (32 / sizeof(BiasT)));
    matmul::Matmul<
        matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, WeightT>,
        matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, InputT>,
        matmul::MatmulType<AscendC::TPosition::CO1, CubeFormat::NZ, float>,
        matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>, FCONV_BIAS_MM_CFG> mm;
    REGIST_MATMUL_OBJ(&biasPipe, GetSysWorkSpacePtr(), mm, mmTiling);
    AscendC::GlobalTensor<WeightT> weightsGm;
    AscendC::GlobalTensor<InputT> inputGm;
    AscendC::GlobalTensor<OutputT> outputGm;
    weightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ WeightT*>(filter), mmTiling->M * mmTiling->Ka);
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(x), mmTiling->Kb * mmTiling->N);
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT*>(y), mmTiling->M * mmTiling->N);
    const uint32_t mTiles = (mmTiling->M + mmTiling->baseM - 1) / mmTiling->baseM;
    const uint32_t nTiles = (mmTiling->N + mmTiling->baseN - 1) / mmTiling->baseN;
    if constexpr (sizeof(InputT) == sizeof(float)) AscendC::SetHF32Mode(true);
    int64_t loadedBiasOffset = -1;
    for (uint32_t tile = AscendC::GetBlockIdx(); tile < mTiles * nTiles; tile += AscendC::GetBlockNum()) {
        const uint32_t mOffset = tile % mTiles * mmTiling->baseM;
        const uint32_t nOffset = tile / mTiles * mmTiling->baseN;
        const uint32_t currentM = (mmTiling->M - mOffset < mmTiling->baseM ? mmTiling->M - mOffset : mmTiling->baseM);
        const uint32_t currentN = (mmTiling->N - nOffset < mmTiling->baseN ? mmTiling->N - nOffset : mmTiling->baseN);
        // Pad M in L0C to 16 rows, including pointwise channel tails.
        const uint32_t alignedM = (currentM + 15) / 16 * 16;
        if (loadedBiasOffset != mOffset) {
            FconvLoadBias(biasGm, biasTile, mOffset, currentM);
            loadedBiasOffset = mOffset;
        }
        FconvSeedBias(biasPipe, cTile, biasTile, biasA, biasB, alignedM, (currentN + 15) / 16 * 16,
            sizeof(InputT) == sizeof(float));
        mm.SetOrgShape(mmTiling->M, mmTiling->N, mmTiling->Ka, mmTiling->Kb);
        mm.SetTail(currentM, currentN);
        mm.SetTensorA(weightsGm[mOffset * mmTiling->Ka], false);
        mm.SetTensorB(inputGm[nOffset], false);
        mm.Iterate(true, cTile);
        mm.End();
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::FixpipeParamsV220 fix{};
        fix.mSize = currentM;
        fix.nSize = currentN;
        fix.srcStride = alignedM;
        fix.dstStride = mmTiling->N;
        fix.ndNum = 1;
        if constexpr (sizeof(OutputT) == sizeof(float)) fix.quantPre = QuantMode_t::NoQuant;
        else if constexpr (std::is_same<OutputT, bfloat16_t>::value) fix.quantPre = QuantMode_t::F322BF16;
        else fix.quantPre = QuantMode_t::F322F16;
        AscendC::Fixpipe<OutputT, float, AscendC::CFG_ROW_MAJOR>(outputGm[mOffset * mmTiling->N + nOffset], cTile, fix);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if constexpr (sizeof(InputT) == sizeof(float)) AscendC::SetHF32Mode(false);
}
#endif
