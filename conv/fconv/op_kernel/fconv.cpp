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
#include <type_traits>

using namespace AscendC;

// Use the MDL template for the large pointwise GEMM. Compared with the basic
// Norm template it pipelines the L1/L0 movement more aggressively. Keep
// intrinsicsCheck enabled because the ND B row is Dout * Hout * Wout and may
// exceed the 16-bit MTE2 instruction limit. Unit flags reduce synchronization
// overhead without changing the matrix layout or numerical operation.
constexpr static auto FCONV_POINTWISE_MM_CFG =
    GetMDLConfig(true, false, 0, false, false, false, true);

// Load one flattened Hout x Wout tile into L0B. Each iteration moves one
// C0 x 16 B fractal. Wout and tile boundaries are 16-element aligned,
// so a fractal never crosses an input-row boundary even when the tile does.
template <typename T>
__aicore__ inline void LoadFusedHoutWoutTile(
    const AscendC::LocalTensor<T>& dst, const AscendC::LocalTensor<T>& src,
    const AscendC::LoadData2DParams& baseParams, uint32_t kPart, uint32_t bKBlocks,
    uint32_t b1ChannelStride, uint32_t win, uint32_t wout, uint32_t dominantDiagonal,
    uint32_t hin, uint32_t kh, uint32_t diagHBase, uint32_t kw,
    uint32_t tileBegin, uint16_t tileN)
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
        const uint32_t fragmentEnd =
            tileEnd < (outputRow + 1) * wout ? tileEnd : (outputRow + 1) * wout;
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
__global__ __aicore__ void fconv(GM_ADDR x, GM_ADDR filter, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    using InputT = DTYPE_X1;
    using WeightT = DTYPE_FILTER;
    using OutputT = DTYPE_Y;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FconvTilingData);
    GET_TILING_DATA(tilingData, tiling);

    if constexpr (schMode == FCONV_TPL_SCH_MODE_POINTWISE_MATMUL) {
        // The template tiling key selects AIC_ONLY. Keep this guard because
        // executing an ASCENDC_CUBE_ONLY Matmul implementation on AIV corrupts C.
        if ASCEND_IS_AIV {
            return;
        }
        const AscendC::tiling::TCubeTiling* mmTiling = &tilingData.mmTiling;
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

        const uint32_t mBlockCount =
            (mmTiling->M + mmTiling->singleCoreM - 1) / mmTiling->singleCoreM;
        const uint32_t mBlock = blockIdx % mBlockCount;
        const uint32_t nBlock = blockIdx / mBlockCount;
        const uint64_t mOffset = static_cast<uint64_t>(mBlock) * mmTiling->singleCoreM;
        const uint64_t nOffset = static_cast<uint64_t>(nBlock) * mmTiling->singleCoreN;
        const uint32_t currentM = static_cast<uint32_t>(
            mmTiling->M - mOffset < mmTiling->singleCoreM ?
                mmTiling->M - mOffset : mmTiling->singleCoreM);
        const uint32_t currentN = static_cast<uint32_t>(
            mmTiling->N - nOffset < mmTiling->singleCoreN ?
                mmTiling->N - nOffset : mmTiling->singleCoreN);

        AscendC::TPipe pipe;
        matmul::Matmul<
            matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, WeightT>,
            matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, InputT>,
            matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, OutputT>,
            matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>,
            FCONV_POINTWISE_MM_CFG> mm;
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

        __gm__ WeightT * weights = reinterpret_cast<__gm__ WeightT*>(filter);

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
            for (
                int64_t outBase = coreLinear * ZERO_TILE_ELEMS;
                outBase < totalOutputElems;
                outBase += totalVecCores * ZERO_TILE_ELEMS
            ) {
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
            (weightTaps * static_cast<uint64_t>(Cout) * Cin + GM_BLOCK_ELEMENTS - 1u) /
            GM_BLOCK_ELEMENTS * GM_BLOCK_ELEMENTS;
        __gm__ WeightT* weightsTransposed =
            weightTaps == 1 ? weights : reinterpret_cast<__gm__ WeightT*>(workspace);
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
                    pipe, inputGm, inputPackedGm,
                    static_cast<uint64_t>(N), static_cast<uint64_t>(Cin),
                    static_cast<uint64_t>(Din) * Hin * Win,
                    tilingData.inputPackSpatialTile);
            }
            if (weightTaps > 1) {
                // Only workers that owned input tiles initialized this TPipe.
                // Reclaim their UB before the independent weight task; idle
                // workers can enter it without paying for a redundant reset.
                if (static_cast<uint64_t>(AscendC::GetBlockIdx()) < inputPackTasks) {
                    pipe.Reset();
                }
                FconvWeightTranspose<WeightT> weightTranspose;
                weightTranspose.Run(pipe, weightsGm, weightsTransposedGm,
                                    static_cast<uint64_t>(Cout) * Cin, weightTaps,
                                    tilingData.weightTransposeTapTile, tilingData.weightTransposeChannelTile,
                                    inputPackTasks);
            }
        }

        // Outside both guards, before AIC reads the weights.
        // Also completes output initialization on all participating AIVs.
        AscendC::SyncAll<false>();

        // AIV work is complete; only AIC allocates cube buffers and runs the convolution.
        if ASCEND_IS_AIC {
            constexpr uint32_t A1_SLOT_COUNT = 3;
            constexpr uint32_t CIN_TILE_SIZE = 128 * sizeof(float) / sizeof(InputT);
            constexpr uint32_t A1_SLOT_ELEMENTS = 128 * CIN_TILE_SIZE;
            constexpr uint32_t CHANNEL_BLOCK = 32 / sizeof(InputT);
            constexpr uint32_t BLOCK_ROWS = 16;
            constexpr uint32_t BLOCK_COLS = 32 / sizeof(InputT);
            constexpr uint32_t BLOCK_ELEMENTS = BLOCK_ROWS * BLOCK_COLS;
            constexpr int64_t A1_RESERVED_BYTES =
                A1_SLOT_COUNT * A1_SLOT_ELEMENTS * sizeof(WeightT);
            const int64_t B1_RESERVED_BYTES = static_cast<int64_t>(l1Bytes) - A1_RESERVED_BYTES;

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
            AscendC::LocalTensor<WeightT> a2Local =
                l0aAllocator.Alloc<AscendC::TPosition::A2, WeightT>(maxAElements);
            AscendC::LocalTensor<InputT> b2Local =
                l0bAllocator.Alloc<AscendC::TPosition::B2, InputT>(2 * bSlotElements);
            AscendC::LocalTensor<float> cLocal = l0cAllocator.Alloc<AscendC::TPosition::CO1, float>(2 * cHalfElements);

            // Reserve slot events through TPipe on AIC only; these events do not exist on AIV.
            AscendC::TEventID a1Ready[A1_SLOT_COUNT]{}; // GM -> A1 slot i is ready
            AscendC::TEventID a1Reusable[A1_SLOT_COUNT]{}; // A1 slot i can be overwritten
            AscendC::TEventID b1CopyReady{}; // GM -> B1 copy is ready
            AscendC::TEventID b1CopyReusable{}; // B1 region can be overwritten
            AscendC::TEventID aReady[2]{}; // Loads into half i of L0A/L0B are ready
            AscendC::TEventID aReusable[2]{}; // Half i of L0A/L0B can be reassigned
            AscendC::TEventID cReady[2]{}; // Result in half i of L0C is ready
            AscendC::TEventID cReusable[2]{}; // Half i of L0C can be reassigned
            AscendC::TEventID fixDone{}; // Previous output transfer has reached GM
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
            AscendC::DataCopyParams copyBRows{};
            copyBRows.blockLen = static_cast<uint16_t>(Win);
            copyBRows.srcStride = 0;
            copyBRows.dstStride = 0;
            bool fixPending = false;
            int64_t prefetchedB1Task = -1;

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
                    const int64_t b1TaskId = cinBlock * diagonalGroupCount + diagonalGroup;
                    const int64_t flatTaskBase = b1TaskId * coutBlockCount;
                    const int64_t firstCoutBlock =
                        (coreIdx + coreCount - flatTaskBase % coreCount) % coreCount;
                    if (firstCoutBlock >= coutBlockCount) {
                        continue;
                    }

                    const int64_t diagHBase = diagonalGroup * numDiag;
                    const int64_t diagHNow = diagHBase + numDiag <= fusedRows ? numDiag : fusedRows - diagHBase;

                    if (diagHNow > 0) {
                        const bool b1WasPrefetched = b1TaskId == prefetchedB1Task;
                        if (b1WasPrefetched) {
                            prefetchedB1Task = -1;
                        }

                        // Advance from this core's final Cout block to its next item in the
                        // flattened (B1 slab, Cout block) schedule.
                        const int64_t lastCoutBlock = firstCoutBlock +
                            (coutBlockCount - 1 - firstCoutBlock) / coreCount * coreCount;
                        const int64_t nextFlatTask = flatTaskBase + lastCoutBlock + coreCount;
                        const int64_t nextB1Task = nextFlatTask < totalB1Tasks * coutBlockCount ?
                                                       nextFlatTask / coutBlockCount : -1;

                        int64_t nextB1CinBase = 0;
                        int64_t nextB1CinNow = 0;
                        int64_t nextB1DiagHBase = 0;
                        int64_t nextB1DiagHNow = 0;
                        if (nextB1Task >= 0) {
                            const int64_t nextB1CinBlock = nextB1Task / diagonalGroupCount;
                            const int64_t nextB1DiagonalGroup = nextB1Task % diagonalGroupCount;
                            nextB1CinBase = nextB1CinBlock * cinSize;
                            nextB1CinNow = nextB1CinBase + cinSize <= Cin ? cinSize : Cin - nextB1CinBase;
                            nextB1DiagHBase = nextB1DiagonalGroup * numDiag;
                            nextB1DiagHNow = nextB1DiagHBase + numDiag <= fusedRows ?
                                                numDiag : fusedRows - nextB1DiagHBase;
                        }
                        const bool prefetchNextB1 =
                            nextB1Task >= 0 && diagHNow == numDiag && nextB1DiagHNow == numDiag &&
                            nextB1CinNow == cinNow;

                        /**************************************************************************** */
                        // Packed GM -> B1 once for the complete input width.  CATLASS uses the
                        // same NC1HWC0 copy: one C0-wide position is one 32-byte block.
                        // B1 layout: [cinNow / C0][padded fused D*H rows][Win][C0].
                        if (!b1WasPrefetched) {
                            // All previous B1 -> L0B reads must finish before B1 is overwritten.
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(b1CopyReusable);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(b1CopyReusable);

                            copyBRows.blockCount = static_cast<uint16_t>(diagHNow);

                            for (uint32_t ci = 0; ci < static_cast<uint32_t>(cinNow); ci += CHANNEL_BLOCK) {
                                const int64_t srcOffset = ((cinBase + ci) / CHANNEL_BLOCK) * packedChannelStride +
                                                          diagHBase * Win * CHANNEL_BLOCK;
                                const uint32_t dstOffset =
                                    (ci / CHANNEL_BLOCK) * static_cast<uint32_t>(b1ChannelStride) * CHANNEL_BLOCK;
                                AscendC::DataCopy(b1Local[dstOffset], inputPackedGm[srcOffset], copyBRows);
                            }

                            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(b1CopyReady);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(b1CopyReady);
                        }
                        /**************************************************************************** */

                        bool tilePrefetched = false;
                        bool b1CopyInFlight = false;
                        uint32_t b1PrefetchedRows = 0;
                        const int64_t diagonalEnd = diagHBase + diagHNow;

                        // This loop defines M dimension in L0A x L0B.
                        for (int64_t coutBlock = firstCoutBlock; coutBlock < coutBlockCount;
                             coutBlock += coreCount) {
                            const int64_t coutBase = coutBlock * coutSize;
                            const int64_t coutNow = (coutBase + coutSize <= Cout) ? coutSize : (Cout - coutBase);
                            const uint16_t M = static_cast<uint16_t>(coutNow);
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
                            loadB.srcStride =
                                static_cast<uint16_t>(b1ChannelStride >> 4);
                            loadB.sid = 0;
                            loadB.dstGap = 0; // Set from the current flattened tile's N-fractal count.
                            loadB.ifTranspose = false;
                            loadB.addrMode = 0;

                            for (int64_t dominantDiagonal = diagHBase / Hin;
                                 dominantDiagonal <= (diagonalEnd - 1) / Hin; ++dominantDiagonal) {
                                const int64_t inputRowBegin =
                                    diagHBase > dominantDiagonal * Hin ? diagHBase - dominantDiagonal * Hin : 0;
                                const int64_t inputRowEnd = diagonalEnd < (dominantDiagonal + 1) * Hin ?
                                                                diagonalEnd - dominantDiagonal * Hin :
                                                                Hin;
                                const int64_t kdBegin = dominantDiagonal < Kd ? dominantDiagonal : Kd - 1;
                                const int64_t kdEnd = dominantDiagonal - Dout + 1 > 0 ? dominantDiagonal - Dout + 1 : 0;
                                const int64_t khBegin = inputRowBegin - Hout + 1 > 0 ? inputRowBegin - Hout + 1 : 0;
                                const int64_t khEnd = inputRowEnd < Kh ? inputRowEnd - 1 : Kh - 1;

                                for (int64_t kd = kdBegin; kd >= kdEnd; --kd) {
                                    for (int64_t kh = khBegin; kh <= khEnd; ++kh) {
                                        const int64_t depth = dominantDiagonal - kd;

                                        // Fuse Hout and Wout exactly as in the simulator and
                                        // consume at most 128 consecutive output positions.
                                        const int64_t rowBegin = inputRowBegin - kh > 0 ? inputRowBegin - kh : 0;
                                        const int64_t rowEnd = inputRowEnd - kh < Hout ? inputRowEnd - kh : Hout;
                                        const uint32_t spatialBegin = static_cast<uint32_t>(rowBegin * Wout);
                                        const uint32_t spatialEnd = static_cast<uint32_t>(rowEnd * Wout);
                                        const uint32_t outputTileCount =
                                            (spatialEnd - spatialBegin + OUTPUT_TILE_SIZE - 1) / OUTPUT_TILE_SIZE;
                                        int64_t nextCoutBlock = coutBlock;
                                        int64_t nextDominantDiagonal = dominantDiagonal;
                                        int64_t nextKh = kh;
                                        int64_t nextKd = kd;
                                        bool hasNextATile = true;
                                        if (kh < khEnd) {
                                            ++nextKh;
                                        } else if (kd > kdEnd) {
                                            --nextKd;
                                            nextKh = khBegin;
                                        } else if (dominantDiagonal < (diagonalEnd - 1) / Hin) {
                                            ++nextDominantDiagonal;
                                            nextKd = nextDominantDiagonal < Kd ? nextDominantDiagonal : Kd - 1;
                                            const int64_t nextInputRowBegin =
                                                diagHBase > nextDominantDiagonal * Hin ?
                                                    diagHBase - nextDominantDiagonal * Hin :
                                                    0;
                                            nextKh =
                                                nextInputRowBegin - Hout + 1 > 0 ? nextInputRowBegin - Hout + 1 : 0;
                                        } else if (coutBlock + coreCount < coutBlockCount) {
                                            nextCoutBlock += coreCount;
                                            nextDominantDiagonal = diagHBase / Hin;
                                            nextKd = nextDominantDiagonal < Kd ? nextDominantDiagonal : Kd - 1;
                                            const int64_t nextInputRowBegin = diagHBase - nextDominantDiagonal * Hin;
                                            nextKh =
                                                nextInputRowBegin - Hout + 1 > 0 ? nextInputRowBegin - Hout + 1 : 0;
                                        } else {
                                            hasNextATile = false;
                                        }
                                        const int64_t nextCoutBase = nextCoutBlock * coutSize;
                                        const uint16_t nextM = static_cast<uint16_t>(
                                            nextCoutBase + coutSize <= Cout ? coutSize : Cout - nextCoutBase);

                                        // The first tile fills all slots here. Later tiles were
                                        // prefetched slot-by-slot at the tail of the preceding tile.
                                        const bool currentTilePrefetched = tilePrefetched;
                                        if (!currentTilePrefetched) {
                                            for (uint32_t kw = 0; kw < A1_SLOT_COUNT; ++kw) {
                                                const int64_t tapBase = kd * (Kh * Kw) + kh * Kw + kw;
                                                const int64_t weightOffset =
                                                    tapBase * (Cout * Cin) + coutBase * Cin + cinBase;
                                                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(a1Reusable[kw]);
                                                AscendC::DataCopy(
                                                    a1Local[kw * A1_SLOT_ELEMENTS], weightsTransposedGm[weightOffset],
                                                    AscendC::Nd2NzParams{
                                                        1, M, K, 0, static_cast<uint16_t>(Cin), M, 1, 0});
                                                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(a1Ready[kw]);
                                            }
                                        }
                                        tilePrefetched = false;

                                        // The preceding tile normally primes K-half 0 for
                                        // (rowBegin, kw=0) during its final MMAD.
                                        if (!currentTilePrefetched) {
                                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(a1Ready[0]);
                                            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(aReusable[0]);
                                            for (uint32_t mi = 0; mi < mBlocks; ++mi) {
                                                AscendC::LoadData(
                                                    a2Local[mi * BLOCK_ROWS * halfK], a1Local[mi * BLOCK_ELEMENTS],
                                                    loadA);
                                            }
                                            const uint16_t firstN = static_cast<uint16_t>(
                                                spatialEnd - spatialBegin < OUTPUT_TILE_SIZE ?
                                                    spatialEnd - spatialBegin : OUTPUT_TILE_SIZE);
                                            LoadFusedHoutWoutTile(
                                                b2Local, b1Local, loadB, 0, bKBlocks,
                                                static_cast<uint32_t>(b1ChannelStride),
                                                static_cast<uint32_t>(Win), static_cast<uint32_t>(Wout),
                                                static_cast<uint32_t>(dominantDiagonal), static_cast<uint32_t>(Hin),
                                                static_cast<uint32_t>(kh), static_cast<uint32_t>(diagHBase), 0,
                                                spatialBegin, firstN);
                                            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(aReady[0]);
                                        }

                                        for (uint32_t outputTile = 0; outputTile < outputTileCount; ++outputTile) {
                                            const uint32_t tileBegin =
                                                spatialBegin + outputTile * OUTPUT_TILE_SIZE;
                                            const uint16_t N = static_cast<uint16_t>(
                                                spatialEnd - tileBegin < OUTPUT_TILE_SIZE ?
                                                    spatialEnd - tileBegin : OUTPUT_TILE_SIZE);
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
                                                    }

                                                    mm.cmatrixInitVal = kw == 0 && kPart == 0;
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

                                                    // Prefetch the next item in output-tile order:
                                                    // (tile, kw, K0), (tile, kw, K1), then kw+1.
                                                    const bool isLastStep = outputTile + 1 == outputTileCount &&
                                                        kw + 1 == A1_SLOT_COUNT && kPart == 1;
                                                    if (!isLastStep) {
                                                        const uint32_t nextPart = kPart ^ 1u;
                                                        uint32_t nextKw = kw;
                                                        uint32_t nextOutputTile = outputTile;
                                                        if (kPart == 1) {
                                                            ++nextKw;
                                                            if (nextKw == A1_SLOT_COUNT) {
                                                                nextKw = 0;
                                                                ++nextOutputTile;
                                                            }
                                                        }

                                                        const uint32_t nextTileBegin =
                                                            spatialBegin + nextOutputTile * OUTPUT_TILE_SIZE;
                                                        const uint16_t nextN = static_cast<uint16_t>(
                                                            spatialEnd - nextTileBegin < OUTPUT_TILE_SIZE ?
                                                                spatialEnd - nextTileBegin : OUTPUT_TILE_SIZE);

                                                        if (nextOutputTile == 0 && nextPart == 0) {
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
                                                            b2Local[nextPart * bSlotElements], b1Local, loadB,
                                                            nextPart, bKBlocks,
                                                            static_cast<uint32_t>(b1ChannelStride),
                                                            static_cast<uint32_t>(Win), static_cast<uint32_t>(Wout),
                                                            static_cast<uint32_t>(dominantDiagonal),
                                                            static_cast<uint32_t>(Hin), static_cast<uint32_t>(kh),
                                                            static_cast<uint32_t>(diagHBase), nextKw,
                                                            nextTileBegin, nextN);
                                                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(aReady[nextPart]);

                                                        // On the final local B1 sweep, replace every complete
                                                        // input row whose last B1 -> L0B read was issued above.
                                                        // A flattened N tile can finish several rows at once.
                                                        if (prefetchNextB1 && coutBlock == lastCoutBlock &&
                                                            kd == kdEnd && nextKw + 1 == A1_SLOT_COUNT &&
                                                            nextPart == 1) {
                                                            const uint32_t nextTileEnd = nextTileBegin + nextN;
                                                            const uint32_t completedRowBegin =
                                                                nextTileBegin / static_cast<uint32_t>(Wout);
                                                            const uint32_t completedRowEnd =
                                                                nextTileEnd / static_cast<uint32_t>(Wout);

                                                            uint32_t firstDeadOutputRow = 0;
                                                            uint32_t deadRowCount = 0;
                                                            if (kh == khEnd) {
                                                                firstDeadOutputRow = completedRowBegin;
                                                                deadRowCount = completedRowEnd - completedRowBegin;
                                                            } else if (completedRowBegin == 0 && completedRowEnd > 0) {
                                                                // Before khEnd, only input row kh reaches its final
                                                                // use, through output row zero.
                                                                firstDeadOutputRow = 0;
                                                                deadRowCount = 1;
                                                            }

                                                            const int64_t firstDeadRow = dominantDiagonal * Hin +
                                                                firstDeadOutputRow + kh - diagHBase;
                                                            if (deadRowCount > 0 && firstDeadRow >= 0 &&
                                                                firstDeadRow + deadRowCount <= diagHNow) {
                                                                if (b1CopyInFlight) {
                                                                    AscendC::WaitFlag<
                                                                        AscendC::HardEvent::MTE2_MTE1>(b1CopyReady);
                                                                }
                                                                AscendC::SetFlag<
                                                                    AscendC::HardEvent::MTE1_MTE2>(b1CopyReusable);
                                                                AscendC::WaitFlag<
                                                                    AscendC::HardEvent::MTE1_MTE2>(b1CopyReusable);

                                                                copyBRows.blockCount =
                                                                    static_cast<uint16_t>(deadRowCount);
                                                                for (uint32_t ci = 0;
                                                                     ci < static_cast<uint32_t>(nextB1CinNow);
                                                                     ci += CHANNEL_BLOCK) {
                                                                    const int64_t srcOffset =
                                                                        ((nextB1CinBase + ci) / CHANNEL_BLOCK) *
                                                                            packedChannelStride +
                                                                        (nextB1DiagHBase + firstDeadRow) *
                                                                            Win * CHANNEL_BLOCK;
                                                                    const uint32_t dstOffset =
                                                                        (ci / CHANNEL_BLOCK) *
                                                                            static_cast<uint32_t>(b1ChannelStride) *
                                                                            CHANNEL_BLOCK +
                                                                        static_cast<uint32_t>(firstDeadRow) *
                                                                            static_cast<uint32_t>(Win) *
                                                                            CHANNEL_BLOCK;
                                                                    AscendC::DataCopy(
                                                                        b1Local[dstOffset], inputPackedGm[srcOffset],
                                                                        copyBRows);
                                                                }
                                                                AscendC::SetFlag<
                                                                    AscendC::HardEvent::MTE2_MTE1>(b1CopyReady);
                                                                b1CopyInFlight = true;
                                                                b1PrefetchedRows += deadRowCount;
                                                            }
                                                        }

                                                        // The final read of one kw slot happens while K-half 0
                                                        // computes. Replace that slot immediately; its K-half 1
                                                        // MMAD will consume the copy already resident in L0A.
                                                        if (nextOutputTile + 1 == outputTileCount && nextPart == 1) {
                                                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(
                                                                a1Reusable[nextKw]);
                                                            if (hasNextATile) {
                                                                const int64_t nextTapBase =
                                                                    nextKd * (Kh * Kw) + nextKh * Kw + nextKw;
                                                                const int64_t nextWeightOffset =
                                                                    nextTapBase * (Cout * Cin) +
                                                                    nextCoutBase * Cin + cinBase;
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
                                                        const int64_t nextInputRowBegin =
                                                            diagHBase > nextDominantDiagonal * Hin ?
                                                                diagHBase - nextDominantDiagonal * Hin :
                                                                0;
                                                        const int64_t nextRowBegin = nextInputRowBegin - nextKh > 0 ?
                                                                                         nextInputRowBegin - nextKh :
                                                                                         0;
                                                        const int64_t nextInputRowEnd =
                                                            diagonalEnd < (nextDominantDiagonal + 1) * Hin ?
                                                                diagonalEnd - nextDominantDiagonal * Hin : Hin;
                                                        const int64_t nextRowEnd =
                                                            nextInputRowEnd - nextKh < Hout ?
                                                                nextInputRowEnd - nextKh : Hout;
                                                        const uint32_t nextSpatialBegin =
                                                            static_cast<uint32_t>(nextRowBegin * Wout);
                                                        const uint32_t nextSpatialEnd =
                                                            static_cast<uint32_t>(nextRowEnd * Wout);
                                                        const uint16_t nextN = static_cast<uint16_t>(
                                                            nextSpatialEnd - nextSpatialBegin < OUTPUT_TILE_SIZE ?
                                                                nextSpatialEnd - nextSpatialBegin : OUTPUT_TILE_SIZE);
                                                        LoadFusedHoutWoutTile(
                                                            b2Local, b1Local, loadB, 0, bKBlocks,
                                                            static_cast<uint32_t>(b1ChannelStride),
                                                            static_cast<uint32_t>(Win), static_cast<uint32_t>(Wout),
                                                            static_cast<uint32_t>(nextDominantDiagonal),
                                                            static_cast<uint32_t>(Hin), static_cast<uint32_t>(nextKh),
                                                            static_cast<uint32_t>(diagHBase), 0,
                                                            nextSpatialBegin, nextN);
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
                        if (b1PrefetchedRows == static_cast<uint32_t>(nextB1DiagHNow) &&
                            b1PrefetchedRows != 0) {
                            prefetchedB1Task = nextB1Task;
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
    }
}
