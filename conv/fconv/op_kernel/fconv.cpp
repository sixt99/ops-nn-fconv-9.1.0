/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fconv.cpp
 * \brief
 */

#include "fconv.h"
#define ASCENDC_CUBE_ONLY
#include "lib/matmul_intf.h"
#include "kernel_operator.h"
#include "fconv_input_pack.h"
#include "fconv_weight_transpose.h"
#include "fconv_bias.h"
#include "fconv_bias_epilogue.h"
#include <type_traits>

using namespace AscendC;

// Use the MDL template for the large pointwise GEMM. Compared with the basic
// Norm template it pipelines the L1/L0 movement more aggressively. Keep
// intrinsicsCheck enabled because the ND B row is Dout * Hout * Wout and may
// exceed the 16-bit MTE2 instruction limit. Unit flags reduce synchronization
// overhead without changing the matrix layout or numerical operation.
constexpr static auto FCONV_POINTWISE_MM_CFG = GetMDLConfig(true, false, 0, false, false, false, true);
// Pass enUnitFlag=false directly, as in the SDK's CO1-output example.
// An unannotated lambda would be a host function calling device-only APIs.
constexpr static auto FCONV_BIAS_MM_CFG = GetNormalConfig(
    true, false, false, BatchMode::BATCH_LESS_THAN_L1, true,
    IterateOrder::UNDEF, ScheduleType::INNER_PRODUCT, false);

// Load one flattened Hout x Wout tile into L0B. Each iteration moves one
// C0 x 16 B fractal. Wout and tile boundaries are 16-element aligned,
// so a fractal never crosses an input-row boundary even when the tile does.
template <typename T>
__aicore__ inline void LoadFusedHoutWoutTile(
    const AscendC::LocalTensor<T>& dst, const AscendC::LocalTensor<T>& src, const AscendC::LoadData2DParams& baseParams,
    uint32_t kPart, uint32_t bKBlocks, uint32_t b1ChannelStride, uint32_t win, uint32_t wout, uint32_t dominantDiagonal,
    uint32_t hin, uint32_t kh, uint32_t diagHBase, uint32_t kw, uint32_t tileBegin, uint16_t tileN)
{
    constexpr uint32_t BLOCK_COLS = 32 / sizeof(T);
    constexpr uint32_t BLOCK_ELEMENTS = 16 * BLOCK_COLS;
    const uint32_t nFractalCount = static_cast<uint32_t>(tileN) >> 4;
    if (nFractalCount == 0) {
        return;
    }
    AscendC::LoadData2DParams params = baseParams;
    params.dstGap = static_cast<uint16_t>(nFractalCount - 1);

    uint32_t cursor = tileBegin;
    const uint32_t tileEnd = tileBegin + tileN;
    uint32_t nFractal = 0;
    while (cursor < tileEnd) {
        const uint32_t outputRow = cursor / wout;
        const uint32_t fragmentEnd = tileEnd < (outputRow + 1) * wout ? tileEnd : (outputRow + 1) * wout;
        const uint32_t diagonal = dominantDiagonal * hin + outputRow + kh - diagHBase;

        for (; cursor < fragmentEnd; cursor += 16, ++nFractal) {
            const uint32_t fragmentWidthOffset = cursor - outputRow * wout;
            const uint32_t srcOffset =
                (kPart * bKBlocks * b1ChannelStride + diagonal * win + fragmentWidthOffset + kw) * BLOCK_COLS;
            AscendC::LoadData(dst[nFractal * BLOCK_ELEMENTS], src[srcOffset], params);
        }
    }
}

template <uint32_t schMode>
__global__ __aicore__ void fconv(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    using InputT = DTYPE_X1;
    using WeightT = DTYPE_FILTER;
    using OutputT = DTYPE_Y;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FconvTilingData);
    GET_TILING_DATA(tilingData, tiling);
    AscendC::GlobalTensor<float> biasGm;
    if (tilingData.hasBias) {
        biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias), tilingData.Cout);
    }

    if constexpr (schMode == FCONV_TPL_SCH_MODE_POINTWISE_MATMUL) {
        // The template tiling key selects AIC_ONLY. Keep this guard because
        // executing an ASCENDC_CUBE_ONLY Matmul implementation on AIV corrupts C.
        if ASCEND_IS_AIV {
            return;
        }
        const AscendC::tiling::TCubeTiling* mmTiling = &tilingData.mmTiling;
        if (tilingData.hasBias) {
            // One base tile per call permits accumulation into caller-owned L0C.
            AscendC::TPipe biasPipe;
            AscendC::TBuf<AscendC::TPosition::A1> biasBuffer;
            biasPipe.InitBuffer(biasBuffer, 4096);
            auto biasTile = biasBuffer.Get<float>();
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> cAllocator;
            auto cTile = cAllocator.Alloc<AscendC::TPosition::CO1, float>(mmTiling->baseM * mmTiling->baseN);
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> biasAAllocator;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> biasBAllocator;
            auto biasA = biasAAllocator.Alloc<AscendC::TPosition::A2, float>(mmTiling->baseM * 8);
            auto biasB = biasBAllocator.Alloc<AscendC::TPosition::B2, float>(mmTiling->baseN * 8);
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
            return;
        }
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        if (blockIdx >= mmTiling->usedCoreNum) {
            return;
        }

        AscendC::GlobalTensor<WeightT> weightsGm;
        AscendC::GlobalTensor<InputT> inputGm;
        AscendC::GlobalTensor<OutputT> outputGm;
        weightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ WeightT*>(filter), mmTiling->M * mmTiling->Ka);
        inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(x), mmTiling->Kb * mmTiling->N);
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT*>(y), mmTiling->M * mmTiling->N);

        const uint32_t mBlockCount = (mmTiling->M + mmTiling->singleCoreM - 1) / mmTiling->singleCoreM;
        const uint32_t mBlock = blockIdx % mBlockCount;
        const uint32_t nBlock = blockIdx / mBlockCount;
        const uint64_t mOffset = static_cast<uint64_t>(mBlock) * mmTiling->singleCoreM;
        const uint64_t nOffset = static_cast<uint64_t>(nBlock) * mmTiling->singleCoreN;
        const uint32_t currentM = static_cast<uint32_t>(
            mmTiling->M - mOffset < mmTiling->singleCoreM ? mmTiling->M - mOffset : mmTiling->singleCoreM);
        const uint32_t currentN = static_cast<uint32_t>(
            mmTiling->N - nOffset < mmTiling->singleCoreN ? mmTiling->N - nOffset : mmTiling->singleCoreN);

        AscendC::TPipe pipe;
        matmul::Matmul<
            matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, WeightT>,
            matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, InputT>,
            matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, OutputT>,
            matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>, FCONV_POINTWISE_MM_CFG>
            mm;
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, mmTiling);
        mm.SetOrgShape(mmTiling->M, mmTiling->N, mmTiling->Ka, mmTiling->Kb);
        if (currentM < mmTiling->singleCoreM || currentN < mmTiling->singleCoreN) {
            mm.SetTail(currentM, currentN);
        }
        mm.SetTensorA(weightsGm[mOffset * mmTiling->Ka], false);
        mm.SetTensorB(inputGm[nOffset], false);
        if constexpr (sizeof(InputT) == sizeof(float)) {
            AscendC::SetHF32Mode(true);
        }
        mm.IterateAll(outputGm[mOffset * mmTiling->N + nOffset]);
        mm.End();
        if constexpr (sizeof(InputT) == sizeof(float)) {
            AscendC::SetHF32Mode(false);
        }
    } else if constexpr (schMode == FCONV_TPL_SCH_MODE_DIRECT) {
        const uint64_t l1Bytes = tilingData.l1Bytes;
        const uint64_t l0cBytes = tilingData.l0cBytes;
        const int64_t N = tilingData.N;
        const int64_t Cin = tilingData.Cin;
        const int64_t Din = tilingData.Din;
        const int64_t Hin = tilingData.Hin;
        const int64_t Win = tilingData.Win;
        const int64_t Cout = tilingData.Cout;
        const int64_t Kd = tilingData.Kd;
        const int64_t Kh = tilingData.Kh;
        const int64_t Kw = tilingData.Kw;
        const int64_t Dout = tilingData.Dout;
        const int64_t Hout = tilingData.Hout;
        const int64_t Wout = tilingData.Wout;

        const int64_t gemmM = Cout;
        const int64_t gemmN = N * Dout * Hout * Wout;
        const int64_t gemmK = Cin * Kd * Kh * Kw;

        __gm__ WeightT* weights = reinterpret_cast<__gm__ WeightT*>(filter);

        AscendC::GlobalTensor<InputT> inputGm;
        AscendC::GlobalTensor<WeightT> weightsGm;
        AscendC::GlobalTensor<OutputT> outputGm;
        inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(x), N * Cin * Din * Hin * Win);
        weightsGm.SetGlobalBuffer(weights, gemmM * gemmK);
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT*>(y), gemmM * gemmN);

        // Ensure the output tensor is zero
        if ASCEND_IS_AIV {
            constexpr uint32_t ZERO_TILE_ELEMS = 8192;
            AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
            AscendC::LocalTensor<OutputT> zeroUb = ubAllocator.Alloc<OutputT>(ZERO_TILE_ELEMS);
            AscendC::Duplicate(zeroUb, static_cast<OutputT>(0), ZERO_TILE_ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            const int64_t totalOutputElems = gemmM * gemmN;
            const int64_t totalVecCores = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
            const int64_t coreLinear = AscendC::GetBlockIdx();
            for (int64_t outBase = coreLinear * ZERO_TILE_ELEMS; outBase < totalOutputElems;
                 outBase += totalVecCores * ZERO_TILE_ELEMS) {
                const int64_t remain = totalOutputElems - outBase;
                const uint32_t copyElems = static_cast<uint32_t>(remain > ZERO_TILE_ELEMS ? ZERO_TILE_ELEMS : remain);
                AscendC::DataCopyExtParams zeroCopyParams;
                zeroCopyParams.blockCount = 1;
                zeroCopyParams.blockLen = copyElems * sizeof(OutputT);
                zeroCopyParams.srcStride = 0;
                zeroCopyParams.dstStride = 0;
                zeroCopyParams.rsv = 0;
                AscendC::DataCopyPad(outputGm[outBase], zeroUb, zeroCopyParams);
            }
            // Finish reading zeroUb before its storage is reused by the transpose.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }

        AscendC::TPipe pipe;

        // [Cout * Cin, taps] -> [taps, Cout * Cin]. A single tap is already in order.
        const uint64_t weightTaps = static_cast<uint64_t>(Kd) * Kh * Kw;
        constexpr uint64_t GM_BLOCK_ELEMENTS = 32 / sizeof(WeightT);
        const uint64_t weightsWorkspaceElements =
            (weightTaps * static_cast<uint64_t>(Cout) * Cin + GM_BLOCK_ELEMENTS - 1u) / GM_BLOCK_ELEMENTS *
            GM_BLOCK_ELEMENTS;
        __gm__ WeightT* weightsTransposed = weightTaps == 1 ? weights : reinterpret_cast<__gm__ WeightT*>(workspace);
        AscendC::GlobalTensor<WeightT> weightsTransposedGm;
        weightsTransposedGm.SetGlobalBuffer(weightsTransposed, weightTaps * Cout * Cin);

        // The packed input follows the 32-byte-aligned transposed-weight region.
        // Layout: [N, Cin / C0, Din, Hin, Win, C0].
        __gm__ InputT* inputPacked = reinterpret_cast<__gm__ InputT*>(workspace) + weightsWorkspaceElements;
        AscendC::GlobalTensor<InputT> inputPackedGm;
        inputPackedGm.SetGlobalBuffer(inputPacked, N * Cin * Din * Hin * Win);
        if ASCEND_IS_AIV {
            uint64_t inputPackTasks;
            {
                FconvInputPack<InputT> inputPack;
                inputPackTasks = inputPack.Run(
                    pipe, inputGm, inputPackedGm, static_cast<uint64_t>(N), static_cast<uint64_t>(Cin),
                    static_cast<uint64_t>(Din) * Hin * Win, tilingData.inputPackSpatialTile);
            }
            if (weightTaps > 1) {
                // Only workers that owned input tiles initialized this TPipe.
                // Reclaim their UB before the independent weight task; idle
                // workers can enter it without paying for a redundant reset.
                if (static_cast<uint64_t>(AscendC::GetBlockIdx()) < inputPackTasks) {
                    pipe.Reset();
                }
                FconvWeightTranspose<WeightT> weightTranspose;
                weightTranspose.Run(
                    pipe, weightsGm, weightsTransposedGm, static_cast<uint64_t>(Cout) * Cin, weightTaps,
                    tilingData.weightTransposeTapTile, tilingData.weightTransposeChannelTile, inputPackTasks);
            }
        }

        // Outside both guards, before AIC reads the weights.
        // Also completes output initialization on all participating AIVs.
        AscendC::SyncAll<false>();

        // AIV work is complete; only AIC allocates cube buffers and runs the convolution.
        if ASCEND_IS_AIC {
            const bool seedAccumulatorBias = tilingData.hasBias && sizeof(OutputT) != sizeof(float);
            constexpr uint32_t A1_SLOT_COUNT = 3;
            constexpr uint32_t CIN_TILE_SIZE = 128 * sizeof(float) / sizeof(InputT);
            constexpr uint32_t A1_SLOT_ELEMENTS = 128 * CIN_TILE_SIZE;
            constexpr uint32_t CHANNEL_BLOCK = 32 / sizeof(InputT);
            constexpr uint32_t BLOCK_ROWS = 16;
            constexpr uint32_t BLOCK_COLS = 32 / sizeof(InputT);
            constexpr uint32_t BLOCK_ELEMENTS = BLOCK_ROWS * BLOCK_COLS;
            constexpr int64_t A1_RESERVED_BYTES = A1_SLOT_COUNT * A1_SLOT_ELEMENTS * sizeof(WeightT);
            const int64_t B1_RESERVED_BYTES = static_cast<int64_t>(l1Bytes) - A1_RESERVED_BYTES - (seedAccumulatorBias ? 4096 : 0);

            const int64_t coutSize = Cout < 128 ? Cout : 128;
            const int64_t cinSize = Cin < CIN_TILE_SIZE ? Cin : CIN_TILE_SIZE;
            // Pad each C0 channel slab to a 512-byte boundary so one
            // LoadData can stride vertically through L0B's K-fractal rows.
            const int64_t b1WidthCapacity = B1_RESERVED_BYTES / (cinSize * sizeof(InputT));
            const int64_t b1ChannelStride = (b1WidthCapacity >> 4) << 4;
            const int64_t numDiag = b1ChannelStride / Win;

            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAllocator;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAllocator;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAllocator;

            const uint32_t maxAElements = static_cast<uint32_t>(coutSize * cinSize);
            const uint32_t maxBElements = static_cast<uint32_t>(cinSize * b1ChannelStride);
            // Two equal B slots hold the two K halves for at most 128 output positions.
            constexpr uint32_t OUTPUT_TILE_SIZE = 128;
            const uint32_t bSlotElements = static_cast<uint32_t>(cinSize / 2 * OUTPUT_TILE_SIZE);
            const uint32_t cHalfElements = static_cast<uint32_t>(l0cBytes / (2 * sizeof(float)));

            constexpr uint32_t NUM_BUFFERS = 1;

            AscendC::TQue<AscendC::TPosition::A1, NUM_BUFFERS> a1Queue;
            AscendC::TQue<AscendC::TPosition::B1, NUM_BUFFERS> b1Queue;
            pipe.InitBuffer(a1Queue, NUM_BUFFERS, A1_RESERVED_BYTES);
            pipe.InitBuffer(b1Queue, NUM_BUFFERS, maxBElements * sizeof(InputT));

            AscendC::LocalTensor<WeightT> a1Local = a1Queue.AllocTensor<WeightT>();
            AscendC::LocalTensor<InputT> b1Local = b1Queue.AllocTensor<InputT>();
            AscendC::LocalTensor<WeightT> a2Local = l0aAllocator.Alloc<AscendC::TPosition::A2, WeightT>(maxAElements);
            AscendC::LocalTensor<InputT> b2Local =
                l0bAllocator.Alloc<AscendC::TPosition::B2, InputT>(2 * bSlotElements);
            AscendC::LocalTensor<float> cLocal = l0cAllocator.Alloc<AscendC::TPosition::CO1, float>(2 * cHalfElements);

            AscendC::TBuf<AscendC::TPosition::A1> biasBuffer;
            AscendC::LocalTensor<float> biasTile;
            if (seedAccumulatorBias) {
                pipe.InitBuffer(biasBuffer, 4096);
                biasTile = biasBuffer.Get<float>();
            }

            // Reserve slot events through TPipe on AIC only; these events do not exist on AIV.
            AscendC::TEventID a1Ready[A1_SLOT_COUNT]{};    // GM -> A1 slot i is ready
            AscendC::TEventID a1Reusable[A1_SLOT_COUNT]{}; // A1 slot i can be overwritten
            AscendC::TEventID b1CopyReady{};               // GM -> B1 copy is ready
            AscendC::TEventID b1CopyReusable{};            // B1 region can be overwritten
            AscendC::TEventID aReady[2]{};                 // Loads into half i of L0A/L0B are ready
            AscendC::TEventID aReusable[2]{};              // Half i of L0A/L0B can be reassigned
            AscendC::TEventID cReady[2]{};                 // Result in half i of L0C is ready
            AscendC::TEventID cReusable[2]{};              // Half i of L0C can be reassigned
            AscendC::TEventID fixDone{};                   // Previous output transfer has reached GM
            // Each kw matrix has an independent A1 lifetime. Once its final
            // A1 -> L0A read finishes, MTE2 can replace that slot immediately.
            for (uint32_t kw = 0; kw < A1_SLOT_COUNT; ++kw) {
                a1Ready[kw] = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
                a1Reusable[kw] = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(a1Reusable[kw]);
            }
            b1CopyReady = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
            b1CopyReusable = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
            aReady[0] = pipe.AllocEventID<AscendC::HardEvent::MTE1_M>();
            aReady[1] = pipe.AllocEventID<AscendC::HardEvent::MTE1_M>();
            aReusable[0] = pipe.AllocEventID<AscendC::HardEvent::M_MTE1>();
            aReusable[1] = pipe.AllocEventID<AscendC::HardEvent::M_MTE1>();
            cReady[0] = pipe.AllocEventID<AscendC::HardEvent::M_FIX>();
            cReady[1] = pipe.AllocEventID<AscendC::HardEvent::M_FIX>();
            cReusable[0] = pipe.AllocEventID<AscendC::HardEvent::FIX_M>();
            cReusable[1] = pipe.AllocEventID<AscendC::HardEvent::FIX_M>();
            fixDone = pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
            // Both A/B slot pairs and both C halves are initially free.
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(aReusable[0]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(aReusable[1]);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cReusable[0]);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cReusable[1]);

            uint32_t cHalf = 0;
            const int64_t coreIdx = AscendC::GetBlockIdx();
            const int64_t coreCount = AscendC::GetBlockNum();
            const int64_t cinBlockCount = (Cin + cinSize - 1) / cinSize;
            const int64_t coutBlockCount = (Cout + coutSize - 1) / coutSize;
            // D and H are contiguous in packed GM, so tile them as one row dimension.
            const int64_t fusedRows = Din * Hin;
            const int64_t diagonalGroupCount = (fusedRows + numDiag - 1) / numDiag;
            const int64_t totalB1Tasks = cinBlockCount * diagonalGroupCount;
            const int64_t packedChannelStride = Din * Hin * Win * CHANNEL_BLOCK;
            int64_t prefetchedA1Task = -1;
            int64_t prefetchedB1Task = -1;
            bool fixPending = false;

            if constexpr (sizeof(InputT) == sizeof(float)) {
                AscendC::SetHF32Mode(true);
            }
            // Every GM write in the AIC compute phase is an output accumulation.
            // Keep atomic-add enabled for the whole phase instead of changing its
            // scalar state around every asynchronous FIX transfer.
            AscendC::SetAtomicAdd<OutputT>();

            // This loop defines K dimension in L0A x L0B.
            for (int64_t cinBlock = 0; cinBlock < cinBlockCount; ++cinBlock) {
                const int64_t cinBase = cinBlock * cinSize;
                const int64_t cinNow = (cinBase + cinSize <= Cin) ? cinSize : (Cin - cinBase);

                for (int64_t diagonalGroup = 0; diagonalGroup < diagonalGroupCount; ++diagonalGroup) {
                    // Flatten (B1 slab, Cout block) so output channels also
                    // contribute independent work. A participating core loads
                    // the slab once and reuses it for all Cout blocks it owns.
                    const int64_t taskId = cinBlock * diagonalGroupCount + diagonalGroup;
                    const int64_t flatTaskBase = taskId * coutBlockCount;
                    const int64_t firstCoutBlock = (coreIdx + coreCount - flatTaskBase % coreCount) % coreCount;
                    if (firstCoutBlock >= coutBlockCount) {
                        continue;
                    }

                    const int64_t diagHBase = diagonalGroup * numDiag;
                    const int64_t diagHNow = diagHBase + numDiag <= fusedRows ? numDiag : fusedRows - diagHBase;

                    if (diagHNow > 0) {
                        bool a1TilePrefetched = taskId == prefetchedA1Task;
                        if (a1TilePrefetched) {
                            prefetchedA1Task = -1;
                        }
                        const int64_t lastCoutBlock =
                            firstCoutBlock + (coutBlockCount - 1 - firstCoutBlock) / coreCount * coreCount;
                        const int64_t nextFlatTask = flatTaskBase + lastCoutBlock + coreCount;
                        const int64_t nextB1Task =
                            nextFlatTask < totalB1Tasks * coutBlockCount ? nextFlatTask / coutBlockCount : -1;
                        const int64_t nextB1CoutBlock = nextB1Task >= 0 ? nextFlatTask % coutBlockCount : 0;
                        int64_t nextB1CinBase = 0;
                        int64_t nextB1CinNow = 0;
                        int64_t nextB1DiagHBase = 0;
                        int64_t nextB1DiagHNow = 0;
                        if (nextB1Task >= 0) {
                            nextB1CinBase = nextB1Task / diagonalGroupCount * cinSize;
                            nextB1CinNow = nextB1CinBase + cinSize <= Cin ? cinSize : Cin - nextB1CinBase;
                            nextB1DiagHBase = nextB1Task % diagonalGroupCount * numDiag;
                            nextB1DiagHNow =
                                nextB1DiagHBase + numDiag <= fusedRows ? numDiag : fusedRows - nextB1DiagHBase;
                        }
                        const bool b1WasPrefetched = taskId == prefetchedB1Task;
                        if (b1WasPrefetched) {
                            prefetchedB1Task = -1;
                        }
                        const bool prefetchNextB1 = nextB1Task >= 0 && diagHNow == numDiag &&
                                                    nextB1DiagHNow == numDiag && nextB1CinNow == cinNow;
                        const bool prefetchNextA1 = nextB1Task >= 0 && nextB1CinNow == cinNow;

                        /**************************************************************************** */
                        // Packed GM -> B1 once for the complete input width.  CATLASS uses the
                        // same NC1HWC0 copy: one C0-wide position is one 32-byte block.
                        // B1 layout: [cinNow / C0][padded fused D*H rows][Win][C0].
                        if (!b1WasPrefetched) {
                            // All previous B1 -> L0B reads must finish before B1 is overwritten.
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(b1CopyReusable);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(b1CopyReusable);

                            AscendC::DataCopyParams copyB{};
                            copyB.blockCount = static_cast<uint16_t>(diagHNow);
                            copyB.blockLen = static_cast<uint16_t>(Win);
                            copyB.srcStride = 0;
                            copyB.dstStride = 0;

                            for (uint32_t ci = 0; ci < static_cast<uint32_t>(cinNow); ci += CHANNEL_BLOCK) {
                                const int64_t srcOffset = ((cinBase + ci) / CHANNEL_BLOCK) * packedChannelStride +
                                                          diagHBase * Win * CHANNEL_BLOCK;
                                const uint32_t dstOffset =
                                    (ci / CHANNEL_BLOCK) * static_cast<uint32_t>(b1ChannelStride) * CHANNEL_BLOCK;
                                AscendC::DataCopy(b1Local[dstOffset], inputPackedGm[srcOffset], copyB);
                            }

                            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(b1CopyReady);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(b1CopyReady);
                        }
                        /**************************************************************************** */

                        bool tilePrefetched = false;
                        bool b1CopyInFlight = false;
                        uint32_t b1PrefetchedDiags = 0;
                        const int64_t diagonalEnd = diagHBase + diagHNow;
                        const int64_t dominantDiagonalBegin = diagHBase / Hin;
                        const int64_t dominantDiagonalEnd = (diagonalEnd - 1) / Hin;
                        AscendC::DataCopyParams copyBRow{};
                        copyBRow.blockCount = 1;
                        copyBRow.blockLen = static_cast<uint16_t>(Win);
                        copyBRow.srcStride = 0;
                        copyBRow.dstStride = 0;

                        // This loop defines M in L0A x L0B. Keeping kd/kh outside
                        // the input-depth sections lets the same three A1 matrices
                        // serve both sides of a D boundary contained in this B1 slab.
                        for (int64_t coutBlock = firstCoutBlock; coutBlock < coutBlockCount; coutBlock += coreCount) {
                            const int64_t coutBase = coutBlock * coutSize;
                            const int64_t coutNow = coutBase + coutSize <= Cout ? coutSize : Cout - coutBase;
                            const uint16_t M = static_cast<uint16_t>(coutNow);
                            if (seedAccumulatorBias && cinBlock == 0) {
                                FconvLoadBias(biasGm, biasTile, coutBase, M);
                            }
                            const uint16_t K = static_cast<uint16_t>(cinNow);
                            const uint32_t mBlocks = M >> 4;
                            const uint16_t halfK = K >> 1;
                            const uint32_t bKBlocks = halfK / CHANNEL_BLOCK;

                            AscendC::LoadData2DParams loadA{};
                            loadA.repeatTimes = static_cast<uint8_t>(halfK / CHANNEL_BLOCK);
                            loadA.srcStride = static_cast<uint16_t>(mBlocks);
                            AscendC::LoadData2DParams loadB{};
                            loadB.startIndex = 0;
                            loadB.repeatTimes = static_cast<uint8_t>(bKBlocks);
                            loadB.srcStride = static_cast<uint16_t>(b1ChannelStride >> 4);
                            loadB.sid = 0;
                            loadB.dstGap = 0;
                            loadB.ifTranspose = false;
                            loadB.addrMode = 0;

                            for (int64_t kd = 0; kd < Kd; ++kd) {
                                for (int64_t kh = 0; kh < Kh; ++kh) {
                                    int64_t firstDominantDiagonal = -1;
                                    int64_t firstRowBegin = 0;
                                    int64_t firstRowEnd = 0;
                                    for (int64_t d = dominantDiagonalBegin; d <= dominantDiagonalEnd; ++d) {
                                        const int64_t depth = d - kd;
                                        if (depth < 0 || depth >= Dout) {
                                            continue;
                                        }
                                        const int64_t inputRowBegin = diagHBase > d * Hin ? diagHBase - d * Hin : 0;
                                        const int64_t inputRowEnd =
                                            diagonalEnd < (d + 1) * Hin ? diagonalEnd - d * Hin : Hin;
                                        const int64_t rowBegin = inputRowBegin - kh > 0 ? inputRowBegin - kh : 0;
                                        const int64_t rowEnd = inputRowEnd - kh < Hout ? inputRowEnd - kh : Hout;
                                        if (rowBegin < rowEnd) {
                                            firstDominantDiagonal = d;
                                            firstRowBegin = rowBegin;
                                            firstRowEnd = rowEnd;
                                            break;
                                        }
                                    }
                                    if (firstDominantDiagonal < 0) {
                                        continue;
                                    }

                                    // Find the next non-empty (cout, kd, kh) A tile. This
                                    // preserves the old slot-by-slot A1/L0 prefetch without
                                    // reloading A when only the input depth section changes.
                                    bool hasNextATile = false;
                                    int64_t nextCoutBlock = 0;
                                    int64_t nextKd = 0;
                                    int64_t nextKh = 0;
                                    int64_t nextDominantDiagonal = 0;
                                    int64_t nextRowBegin = 0;
                                    int64_t nextRowEnd = 0;
                                    for (int64_t cb = coutBlock; cb < coutBlockCount && !hasNextATile;
                                         cb += coreCount) {
                                        const int64_t kdStart = cb == coutBlock ? kd : 0;
                                        for (int64_t kdCandidate = kdStart; kdCandidate < Kd && !hasNextATile;
                                             ++kdCandidate) {
                                            const int64_t khStart = cb == coutBlock && kdCandidate == kd ? kh + 1 : 0;
                                            for (int64_t khCandidate = khStart; khCandidate < Kh && !hasNextATile;
                                                 ++khCandidate) {
                                                for (int64_t d = dominantDiagonalBegin; d <= dominantDiagonalEnd; ++d) {
                                                    const int64_t depth = d - kdCandidate;
                                                    if (depth < 0 || depth >= Dout) {
                                                        continue;
                                                    }
                                                    const int64_t inputRowBegin =
                                                        diagHBase > d * Hin ? diagHBase - d * Hin : 0;
                                                    const int64_t inputRowEnd =
                                                        diagonalEnd < (d + 1) * Hin ? diagonalEnd - d * Hin : Hin;
                                                    const int64_t rowBegin = inputRowBegin - khCandidate > 0 ?
                                                                                 inputRowBegin - khCandidate :
                                                                                 0;
                                                    const int64_t rowEnd = inputRowEnd - khCandidate < Hout ?
                                                                               inputRowEnd - khCandidate :
                                                                               Hout;
                                                    if (rowBegin < rowEnd) {
                                                        hasNextATile = true;
                                                        nextCoutBlock = cb;
                                                        nextKd = kdCandidate;
                                                        nextKh = khCandidate;
                                                        nextDominantDiagonal = d;
                                                        nextRowBegin = rowBegin;
                                                        nextRowEnd = rowEnd;
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if (!hasNextATile && prefetchNextA1) {
                                        nextCoutBlock = nextB1CoutBlock;
                                        const int64_t nextDiagonalEnd = nextB1DiagHBase + nextB1DiagHNow;
                                        const int64_t nextDominantBegin = nextB1DiagHBase / Hin;
                                        const int64_t nextDominantEnd = (nextDiagonalEnd - 1) / Hin;
                                        bool nextTaskTileFound = false;
                                        for (int64_t kdCandidate = 0; kdCandidate < Kd && !nextTaskTileFound;
                                             ++kdCandidate) {
                                            for (int64_t khCandidate = 0; khCandidate < Kh && !nextTaskTileFound;
                                                 ++khCandidate) {
                                                for (int64_t d = nextDominantBegin; d <= nextDominantEnd; ++d) {
                                                    const int64_t depth = d - kdCandidate;
                                                    if (depth < 0 || depth >= Dout) {
                                                        continue;
                                                    }
                                                    const int64_t inputRowBegin =
                                                        nextB1DiagHBase > d * Hin ? nextB1DiagHBase - d * Hin : 0;
                                                    const int64_t inputRowEnd = nextDiagonalEnd < (d + 1) * Hin ?
                                                                                    nextDiagonalEnd - d * Hin :
                                                                                    Hin;
                                                    const int64_t rowBegin = inputRowBegin - khCandidate > 0 ?
                                                                                 inputRowBegin - khCandidate :
                                                                                 0;
                                                    const int64_t rowEnd = inputRowEnd - khCandidate < Hout ?
                                                                               inputRowEnd - khCandidate :
                                                                               Hout;
                                                    if (rowBegin < rowEnd) {
                                                        nextKd = kdCandidate;
                                                        nextKh = khCandidate;
                                                        nextTaskTileFound = true;
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    const int64_t nextCoutBase = nextCoutBlock * coutSize;
                                    const uint16_t nextM = static_cast<uint16_t>(
                                        nextCoutBase + coutSize <= Cout ? coutSize : Cout - nextCoutBase);

                                    const bool currentTilePrefetched = tilePrefetched;
                                    if (!currentTilePrefetched && !a1TilePrefetched) {
                                        for (uint32_t kw = 0; kw < A1_SLOT_COUNT; ++kw) {
                                            const int64_t tapBase = kd * (Kh * Kw) + kh * Kw + kw;
                                            const int64_t weightOffset =
                                                tapBase * (Cout * Cin) + coutBase * Cin + cinBase;
                                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(a1Reusable[kw]);
                                            AscendC::DataCopy(
                                                a1Local[kw * A1_SLOT_ELEMENTS], weightsTransposedGm[weightOffset],
                                                AscendC::Nd2NzParams{1, M, K, 0, static_cast<uint16_t>(Cin), M, 1, 0});
                                            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(a1Ready[kw]);
                                        }
                                    }
                                    a1TilePrefetched = false;
                                    tilePrefetched = false;

                                    if (!currentTilePrefetched) {
                                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(a1Ready[0]);
                                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(aReusable[0]);
                                        for (uint32_t mi = 0; mi < mBlocks; ++mi) {
                                            AscendC::LoadData(
                                                a2Local[mi * BLOCK_ROWS * halfK], a1Local[mi * BLOCK_ELEMENTS], loadA);
                                        }
                                        const uint32_t firstSpatialBegin = static_cast<uint32_t>(firstRowBegin * Wout);
                                        const uint32_t firstSpatialEnd = static_cast<uint32_t>(firstRowEnd * Wout);
                                        const uint16_t firstN = static_cast<uint16_t>(
                                            firstSpatialEnd - firstSpatialBegin < OUTPUT_TILE_SIZE ?
                                                firstSpatialEnd - firstSpatialBegin :
                                                OUTPUT_TILE_SIZE);
                                        LoadFusedHoutWoutTile(
                                            b2Local, b1Local, loadB, 0, bKBlocks,
                                            static_cast<uint32_t>(b1ChannelStride), static_cast<uint32_t>(Win),
                                            static_cast<uint32_t>(Wout), static_cast<uint32_t>(firstDominantDiagonal),
                                            static_cast<uint32_t>(Hin), static_cast<uint32_t>(kh),
                                            static_cast<uint32_t>(diagHBase), 0, firstSpatialBegin, firstN);
                                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(aReady[0]);
                                    }

                                    for (int64_t dominantDiagonal = firstDominantDiagonal;
                                         dominantDiagonal <= dominantDiagonalEnd; ++dominantDiagonal) {
                                        const int64_t depth = dominantDiagonal - kd;
                                        if (depth < 0 || depth >= Dout) {
                                            continue;
                                        }
                                        const int64_t inputRowBegin =
                                            diagHBase > dominantDiagonal * Hin ? diagHBase - dominantDiagonal * Hin : 0;
                                        const int64_t inputRowEnd = diagonalEnd < (dominantDiagonal + 1) * Hin ?
                                                                        diagonalEnd - dominantDiagonal * Hin :
                                                                        Hin;
                                        const int64_t rowBegin = inputRowBegin - kh > 0 ? inputRowBegin - kh : 0;
                                        const int64_t rowEnd = inputRowEnd - kh < Hout ? inputRowEnd - kh : Hout;
                                        if (rowBegin >= rowEnd) {
                                            continue;
                                        }
                                        const uint32_t spatialBegin = static_cast<uint32_t>(rowBegin * Wout);
                                        const uint32_t spatialEnd = static_cast<uint32_t>(rowEnd * Wout);
                                        const uint32_t outputTileCount =
                                            (spatialEnd - spatialBegin + OUTPUT_TILE_SIZE - 1) / OUTPUT_TILE_SIZE;

                                        bool hasNextSection = false;
                                        int64_t nextSectionDiagonal = 0;
                                        int64_t nextSectionRowBegin = 0;
                                        int64_t nextSectionRowEnd = 0;
                                        for (int64_t d = dominantDiagonal + 1; d <= dominantDiagonalEnd; ++d) {
                                            const int64_t nextDepth = d - kd;
                                            if (nextDepth < 0 || nextDepth >= Dout) {
                                                continue;
                                            }
                                            const int64_t nextInputRowBegin =
                                                diagHBase > d * Hin ? diagHBase - d * Hin : 0;
                                            const int64_t nextInputRowEnd =
                                                diagonalEnd < (d + 1) * Hin ? diagonalEnd - d * Hin : Hin;
                                            const int64_t candidateRowBegin =
                                                nextInputRowBegin - kh > 0 ? nextInputRowBegin - kh : 0;
                                            const int64_t candidateRowEnd =
                                                nextInputRowEnd - kh < Hout ? nextInputRowEnd - kh : Hout;
                                            if (candidateRowBegin < candidateRowEnd) {
                                                hasNextSection = true;
                                                nextSectionDiagonal = d;
                                                nextSectionRowBegin = candidateRowBegin;
                                                nextSectionRowEnd = candidateRowEnd;
                                                break;
                                            }
                                        }

                                        for (uint32_t outputTile = 0; outputTile < outputTileCount; ++outputTile) {
                                            const uint32_t tileBegin = spatialBegin + outputTile * OUTPUT_TILE_SIZE;
                                            const uint16_t N = static_cast<uint16_t>(
                                                spatialEnd - tileBegin < OUTPUT_TILE_SIZE ? spatialEnd - tileBegin :
                                                                                            OUTPUT_TILE_SIZE);
                                            // Exactly one partial result owns each output's bias:
                                            // Cin block 0 and the kd=kh=0 contribution.
                                            const bool seedBias = seedAccumulatorBias && cinBlock == 0 && kd == 0 && kh == 0;
                                            AscendC::MmadParams mm{};
                                            mm.m = M;
                                            mm.n = N;
                                            mm.k = halfK;
                                            mm.isBias = false;
                                            // Kw is the innermost convolution loop. All six MMADs
                                            // (three kw values times two K halves) accumulate in one
                                            // L0C half, which is flushed only after kw=2 completes.
                                            for (uint32_t kw = 0; kw < A1_SLOT_COUNT; ++kw) {
                                                for (uint32_t kPart = 0; kPart < 2; ++kPart) {
                                                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(aReady[kPart]);
                                                    if (kw == 0 && kPart == 0) {
                                                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cReusable[cHalf]);
                                                        if (seedBias) {
                                                            // Half 0 already holds this tile's operands. Half 1 is
                                                            // free here; the following prefetch reloads it before use.
                                                            FconvSeedBias(pipe, cLocal[cHalf * cHalfElements], biasTile,
                                                                a2Local[M * halfK].template ReinterpretCast<float>(),
                                                                b2Local[bSlotElements].template ReinterpretCast<float>(),
                                                                M, N, sizeof(InputT) == sizeof(float));
                                                        }
                                                    }

                                                    mm.cmatrixInitVal = !seedBias && kw == 0 && kPart == 0;
                                                    AscendC::Mmad(
                                                        cLocal[cHalf * cHalfElements], a2Local[kPart * M * halfK],
                                                        b2Local[kPart * bSlotElements], mm);
                                                    const bool continuesL0CAccumulation =
                                                        kPart == 0 || kw + 1 < A1_SLOT_COUNT;
                                                    if (continuesL0CAccumulation &&
                                                        (M / BLOCK_ROWS) * (N / BLOCK_ROWS) < 10) {
                                                        AscendC::PipeBarrier<PIPE_M>();
                                                    }
                                                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(aReusable[kPart]);

                                                    // Prefetch in (D section, output tile, kw, K-half)
                                                    // order. The transition to the next D section keeps
                                                    // the current A1 matrices resident.
                                                    const bool hasNextWorkItem =
                                                        outputTile + 1 < outputTileCount || hasNextSection;
                                                    const bool isLastStep =
                                                        !hasNextWorkItem && kw + 1 == A1_SLOT_COUNT && kPart == 1;
                                                    if (!isLastStep) {
                                                        const uint32_t nextPart = kPart ^ 1u;
                                                        uint32_t nextKw = kw;
                                                        uint32_t nextOutputTile = outputTile;
                                                        int64_t nextWorkDominantDiagonal = dominantDiagonal;
                                                        uint32_t nextWorkSpatialBegin = spatialBegin;
                                                        uint32_t nextWorkSpatialEnd = spatialEnd;
                                                        if (kPart == 1) {
                                                            ++nextKw;
                                                            if (nextKw == A1_SLOT_COUNT) {
                                                                nextKw = 0;
                                                                if (outputTile + 1 < outputTileCount) {
                                                                    ++nextOutputTile;
                                                                } else {
                                                                    nextOutputTile = 0;
                                                                    nextWorkDominantDiagonal = nextSectionDiagonal;
                                                                    nextWorkSpatialBegin = static_cast<uint32_t>(
                                                                        nextSectionRowBegin * Wout);
                                                                    nextWorkSpatialEnd =
                                                                        static_cast<uint32_t>(nextSectionRowEnd * Wout);
                                                                }
                                                            }
                                                        }

                                                        const uint32_t nextTileBegin =
                                                            nextWorkSpatialBegin + nextOutputTile * OUTPUT_TILE_SIZE;
                                                        const uint16_t nextN = static_cast<uint16_t>(
                                                            nextWorkSpatialEnd - nextTileBegin < OUTPUT_TILE_SIZE ?
                                                                nextWorkSpatialEnd - nextTileBegin :
                                                                OUTPUT_TILE_SIZE);

                                                        if (nextWorkDominantDiagonal == firstDominantDiagonal &&
                                                            nextOutputTile == 0 && nextPart == 0) {
                                                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(
                                                                a1Ready[nextKw]);
                                                        }
                                                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(
                                                            aReusable[nextPart]);
                                                        const uint32_t a1Offset =
                                                            nextKw * A1_SLOT_ELEMENTS + nextPart * M * halfK;
                                                        for (uint32_t mi = 0; mi < mBlocks; ++mi) {
                                                            AscendC::LoadData(
                                                                a2Local[nextPart * M * halfK + mi * BLOCK_ROWS * halfK],
                                                                a1Local[a1Offset + mi * BLOCK_ELEMENTS], loadA);
                                                        }

                                                        LoadFusedHoutWoutTile(
                                                            b2Local[nextPart * bSlotElements], b1Local, loadB, nextPart,
                                                            bKBlocks, static_cast<uint32_t>(b1ChannelStride),
                                                            static_cast<uint32_t>(Win), static_cast<uint32_t>(Wout),
                                                            static_cast<uint32_t>(nextWorkDominantDiagonal),
                                                            static_cast<uint32_t>(Hin), static_cast<uint32_t>(kh),
                                                            static_cast<uint32_t>(diagHBase), nextKw, nextTileBegin,
                                                            nextN);
                                                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(aReady[nextPart]);

                                                        // Under cout -> kd -> kh -> D-section order, an input
                                                        // row's final read is at its largest valid kd and kh.
                                                        // Replace it immediately with the same physical row of
                                                        // this core's next full B1 slab.
                                                        if (prefetchNextB1 && coutBlock == lastCoutBlock &&
                                                            nextKw + 1 == A1_SLOT_COUNT && nextPart == 1) {
                                                            uint32_t cursor = nextTileBegin;
                                                            const uint32_t nextTileEnd = nextTileBegin + nextN;
                                                            while (cursor < nextTileEnd) {
                                                                const uint32_t outputRow = cursor / Wout;
                                                                const uint32_t fragmentEnd =
                                                                    nextTileEnd < (outputRow + 1) * Wout ?
                                                                        nextTileEnd :
                                                                        (outputRow + 1) * Wout;
                                                                const int64_t inputRow = outputRow + kh;
                                                                const int64_t lastKd = nextWorkDominantDiagonal < Kd ?
                                                                                           nextWorkDominantDiagonal :
                                                                                           Kd - 1;
                                                                const int64_t lastKh =
                                                                    inputRow < Kh ? inputRow : Kh - 1;
                                                                if (kd == lastKd && kh == lastKh &&
                                                                    fragmentEnd == (outputRow + 1) * Wout) {
                                                                    if (b1CopyInFlight) {
                                                                        AscendC::WaitFlag<
                                                                            AscendC::HardEvent::MTE2_MTE1>(b1CopyReady);
                                                                    }
                                                                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(
                                                                        b1CopyReusable);
                                                                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(
                                                                        b1CopyReusable);
                                                                    const uint32_t localDiagonal =
                                                                        static_cast<uint32_t>(
                                                                            nextWorkDominantDiagonal * Hin + inputRow -
                                                                            diagHBase);
                                                                    for (uint32_t ci = 0;
                                                                         ci < static_cast<uint32_t>(nextB1CinNow);
                                                                         ci += CHANNEL_BLOCK) {
                                                                        const int64_t srcOffset =
                                                                            ((nextB1CinBase + ci) / CHANNEL_BLOCK) *
                                                                                packedChannelStride +
                                                                            (nextB1DiagHBase + localDiagonal) * Win *
                                                                                CHANNEL_BLOCK;
                                                                        const uint32_t dstOffset =
                                                                            ((ci / CHANNEL_BLOCK) *
                                                                                 static_cast<uint32_t>(
                                                                                     b1ChannelStride) +
                                                                             localDiagonal *
                                                                                 static_cast<uint32_t>(Win)) *
                                                                            CHANNEL_BLOCK;
                                                                        AscendC::DataCopy(
                                                                            b1Local[dstOffset],
                                                                            inputPackedGm[srcOffset], copyBRow);
                                                                    }
                                                                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(
                                                                        b1CopyReady);
                                                                    b1CopyInFlight = true;
                                                                    ++b1PrefetchedDiags;
                                                                }
                                                                cursor = fragmentEnd;
                                                            }
                                                        }

                                                        // The final read of one kw slot happens while K-half 0
                                                        // computes. Replace that slot immediately; its K-half 1
                                                        // MMAD will consume the copy already resident in L0A.
                                                        if (!hasNextWorkItem && nextPart == 1) {
                                                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(
                                                                a1Reusable[nextKw]);
                                                            if (hasNextATile || prefetchNextA1) {
                                                                const int64_t nextTapBase =
                                                                    nextKd * (Kh * Kw) + nextKh * Kw + nextKw;
                                                                const int64_t nextWeightOffset =
                                                                    nextTapBase * (Cout * Cin) + nextCoutBase * Cin +
                                                                    (hasNextATile ? cinBase : nextB1CinBase);
                                                                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(
                                                                    a1Reusable[nextKw]);
                                                                AscendC::DataCopy(
                                                                    a1Local[nextKw * A1_SLOT_ELEMENTS],
                                                                    weightsTransposedGm[nextWeightOffset],
                                                                    AscendC::Nd2NzParams{
                                                                        1, nextM, K, 0, static_cast<uint16_t>(Cin),
                                                                        nextM, 1, 0});
                                                                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(
                                                                    a1Ready[nextKw]);
                                                            }
                                                        }
                                                    } else if (hasNextATile) {
                                                        // Buffer 1 serves this final MMAD. Prime buffer 0
                                                        // for the next A tile while that MMAD is running.
                                                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(a1Ready[0]);
                                                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(aReusable[0]);
                                                        AscendC::LoadData2DParams nextLoadA = loadA;
                                                        const uint32_t nextMBlocks = nextM >> 4;
                                                        nextLoadA.srcStride = static_cast<uint16_t>(nextMBlocks);
                                                        for (uint32_t mi = 0; mi < nextMBlocks; ++mi) {
                                                            AscendC::LoadData(
                                                                a2Local[mi * BLOCK_ROWS * halfK],
                                                                a1Local[mi * BLOCK_ELEMENTS], nextLoadA);
                                                        }
                                                        const uint32_t nextSpatialBegin =
                                                            static_cast<uint32_t>(nextRowBegin * Wout);
                                                        const uint32_t nextSpatialEnd =
                                                            static_cast<uint32_t>(nextRowEnd * Wout);
                                                        const uint16_t nextN = static_cast<uint16_t>(
                                                            nextSpatialEnd - nextSpatialBegin < OUTPUT_TILE_SIZE ?
                                                                nextSpatialEnd - nextSpatialBegin :
                                                                OUTPUT_TILE_SIZE);
                                                        LoadFusedHoutWoutTile(
                                                            b2Local, b1Local, loadB, 0, bKBlocks,
                                                            static_cast<uint32_t>(b1ChannelStride),
                                                            static_cast<uint32_t>(Win), static_cast<uint32_t>(Wout),
                                                            static_cast<uint32_t>(nextDominantDiagonal),
                                                            static_cast<uint32_t>(Hin), static_cast<uint32_t>(nextKh),
                                                            static_cast<uint32_t>(diagHBase), 0, nextSpatialBegin,
                                                            nextN);
                                                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(aReady[0]);
                                                        tilePrefetched = true;
                                                    }
                                                }
                                            }

                                            AscendC::FixpipeParamsV220 fix{};
                                            fix.mSize = M;
                                            fix.nSize = N;
                                            fix.srcStride = M;
                                            fix.dstStride = static_cast<uint32_t>(Dout * Hout * Wout);
                                            if constexpr (sizeof(OutputT) == sizeof(float)) {
                                                fix.quantPre = QuantMode_t::NoQuant;
                                            } else if constexpr (std::is_same<OutputT, bfloat16_t>::value) {
                                                fix.quantPre = QuantMode_t::F322BF16;
                                            } else {
                                                fix.quantPre = QuantMode_t::F322F16;
                                            }
                                            fix.ndNum = 1;
                                            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(cReady[cHalf]);
                                            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(cReady[cHalf]);
                                            // Keep at most one atomic Fixpipe outstanding. Delay
                                            // this wait until the next output is ready so the prior
                                            // transfer overlaps the next tile's MMAD and prefetch.
                                            if (fixPending) {
                                                AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(fixDone);
                                                fixPending = false;
                                            }
                                            AscendC::Fixpipe<OutputT, float, AscendC::CFG_ROW_MAJOR>(
                                                outputGm[(coutBase * Dout + depth) * Hout * Wout + tileBegin],
                                                cLocal[cHalf * cHalfElements], fix);
                                            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cReusable[cHalf]);
                                            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(fixDone);
                                            fixPending = true;
                                            cHalf ^= 1u;
                                        }
                                    }
                                }
                            }
                        }
                        if (b1CopyInFlight) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(b1CopyReady);
                        }
                        if (b1PrefetchedDiags == static_cast<uint32_t>(nextB1DiagHNow) && b1PrefetchedDiags != 0) {
                            prefetchedB1Task = nextB1Task;
                        }
                        if (prefetchNextA1) {
                            prefetchedA1Task = nextB1Task;
                        }
                    }
                }
            }
            // Consume the last release (or initial free token for an unused slot).
            for (uint32_t kw = 0; kw < A1_SLOT_COUNT; ++kw) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(a1Reusable[kw]);
                pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(a1Ready[kw]);
                pipe.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(a1Reusable[kw]);
            }
            pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(b1CopyReady);
            pipe.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(b1CopyReusable);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(aReusable[0]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(aReusable[1]);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cReusable[0]);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cReusable[1]);
            // Retire the final output transfer before clearing atomic mode.
            if (fixPending) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(fixDone);
            }
            AscendC::SetAtomicNone();
            pipe.ReleaseEventID<AscendC::HardEvent::MTE1_M>(aReady[0]);
            pipe.ReleaseEventID<AscendC::HardEvent::MTE1_M>(aReady[1]);
            pipe.ReleaseEventID<AscendC::HardEvent::M_MTE1>(aReusable[0]);
            pipe.ReleaseEventID<AscendC::HardEvent::M_MTE1>(aReusable[1]);
            pipe.ReleaseEventID<AscendC::HardEvent::M_FIX>(cReady[0]);
            pipe.ReleaseEventID<AscendC::HardEvent::M_FIX>(cReady[1]);
            pipe.ReleaseEventID<AscendC::HardEvent::FIX_M>(cReusable[0]);
            pipe.ReleaseEventID<AscendC::HardEvent::FIX_M>(cReusable[1]);
            pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(fixDone);
            if constexpr (sizeof(InputT) == sizeof(float)) {
                AscendC::SetHF32Mode(false);
            }
        }
        // Broadcast bias after every AIC has completed its atomic reductions.
        if constexpr (sizeof(OutputT) == sizeof(float)) {
            if (tilingData.hasBias) {
                AscendC::SyncAll<false>();
                if ASCEND_IS_AIV {
                    pipe.Reset();
                    // This kernel is not a template: discarded branches must
                    // still type-check in FP16/BF16 builds. Only FP32 executes here.
                    AscendC::GlobalTensor<float> biasOutputGm;
                    biasOutputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y), Cout * gemmN);
                    FconvAddBiasAtEnd(pipe, biasOutputGm, biasGm, Cout, gemmN,
                        AscendC::GetBlockIdx(), AscendC::GetBlockNum() * AscendC::GetSubBlockNum());
                }
            }
        }
    }
}
