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
 * \file fconv_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "fconv/op_kernel/fconv_tiling_data.h"
#include "fconv/op_kernel/fconv_tiling_key.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/matrix/matmul_tiling.h"
#include "matmul/bmm_tiling.h"


namespace optiling {

struct FconvCompileInfo {};

namespace {
constexpr uint32_t FCONV_DIRECT_TILING_KEY = 0;
constexpr uint32_t FCONV_POINTWISE_MATMUL_TILING_KEY = 1;
constexpr uint32_t FCONV_DEFAULT_BLOCK_DIM = 20;
constexpr uint32_t FCONV_MAX_BLOCK_DIM = 20;
constexpr char FCONV_BLOCK_DIM_ENV[] = "FCONV_BLOCK_DIM";
constexpr int64_t FCONV_MATMUL_N_ALIGNMENT = 16;
constexpr int64_t FCONV_WIDE_N_THRESHOLD = 65536;
constexpr int64_t FCONV_WIDE_N_TO_M_RATIO = 8;
constexpr size_t FCONV_WORKSPACE_NUM = 1;
constexpr size_t FCONV_DIM_NUM = 5;
constexpr size_t DIM_N = 0;
constexpr size_t DIM_C = 1;
constexpr size_t DIM_D = 2;
constexpr size_t DIM_H = 3;
constexpr size_t DIM_W = 4;

uint32_t GetFconvBlockDim()
{
    const char *envValue = std::getenv(FCONV_BLOCK_DIM_ENV);
    if (envValue == nullptr || envValue[0] == '\0') {
        return FCONV_DEFAULT_BLOCK_DIM;
    }

    errno = 0;
    char *parseEnd = nullptr;
    const unsigned long parsedValue = std::strtoul(envValue, &parseEnd, 10);
    if (errno != 0 || parseEnd == envValue || *parseEnd != '\0' ||
        parsedValue == 0 || parsedValue > FCONV_MAX_BLOCK_DIM) {
        return FCONV_DEFAULT_BLOCK_DIM;
    }
    return static_cast<uint32_t>(parsedValue);
}

// Experiments are selected during host tiling, so one installed binary can
// benchmark both paths. Invalid tile overrides leave the capacity-safe default.
uint32_t GetPreprocessTile(const char* name, uint32_t fallback, uint32_t alignment)
{
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') return fallback;
    errno = 0;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (errno != 0 || end == value || *end != '\0' || parsed == 0 ||
        parsed > fallback || parsed % alignment != 0) return fallback;
    return static_cast<uint32_t>(parsed);
}

int64_t GetShapeElementCount(const gert::StorageShape *shape)
{
    if (shape == nullptr) {
        return 0;
    }

    const auto storageShape = shape->GetStorageShape();
    const auto dimNum = storageShape.GetDimNum();
    if (dimNum == 0) {
        return 0;
    }

    int64_t elementCount = 1;
    for (size_t i = 0; i < dimNum; ++i) {
        const int64_t dim = storageShape.GetDim(i);
        if (dim <= 0) {
            return 0;
        }
        elementCount *= dim;
    }
    return elementCount;
}

int64_t GetStorageDim(const gert::StorageShape *shape, size_t dimIndex)
{
    return shape->GetStorageShape().GetDim(dimIndex);
}
} // namespace

// tiling 分发入口
static ge::graphStatus FconvTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);

    const auto *xShape = context->GetInputShape(0);
    const auto *filterShape = context->GetInputShape(1);
    const auto *yShape = context->GetOutputShape(0);
    const auto *xDesc = context->GetInputDesc(0);
    const auto *filterDesc = context->GetInputDesc(1);
    const auto *yDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, filterShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, filterDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    OP_CHECK_IF(xShape->GetStorageShape().GetDimNum() != FCONV_DIM_NUM ||
                    filterShape->GetStorageShape().GetDimNum() != FCONV_DIM_NUM ||
                    yShape->GetStorageShape().GetDimNum() != FCONV_DIM_NUM,
                OP_LOGE(context->GetNodeName(), "Fconv tiling expects 5D NCDHW tensors."),
                return ge::GRAPH_FAILED);

    FconvTilingData tilingData {};
    const ge::DataType dataType = xDesc->GetDataType();
    OP_CHECK_IF((dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16 && dataType != ge::DT_BF16) ||
                    filterDesc->GetDataType() != dataType || yDesc->GetDataType() != dataType,
                OP_LOGE(context->GetNodeName(),
                        "Fconv requires x, filter, and y to share FP32, FP16, or BF16 dtype."),
                return ge::GRAPH_FAILED);
    const uint64_t elementBytes = dataType == ge::DT_FLOAT ? sizeof(float) : sizeof(uint16_t);
    const uint64_t c0 = 32u / elementBytes;
    const auto matmulDataType = dataType == ge::DT_FLOAT ? matmul_tiling::DataType::DT_FLOAT :
        (dataType == ge::DT_FLOAT16 ? matmul_tiling::DataType::DT_FLOAT16 : matmul_tiling::DataType::DT_BF16);
    tilingData.totalLength = GetShapeElementCount(yShape);
    const int64_t filterElementCount = GetShapeElementCount(filterShape);
    OP_CHECK_IF(tilingData.totalLength <= 0 || filterElementCount <= 0,
                OP_LOGE(context->GetNodeName(), "Invalid input shape for Fconv tiling."),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    // The direct-convolution path uses one AIC and two AIVs per block. The
    // pointwise path below is a pure multicore Matmul and uses AICs only.
    const uint32_t requestedBlockDim = GetFconvBlockDim();
    uint32_t blockDim = requestedBlockDim;
    OP_CHECK_IF(blockDim == 0,
                OP_LOGE(context->GetNodeName(), "Fconv requires available AIC/AIV core groups."),
                return ge::GRAPH_FAILED);
    tilingData.tileNum = blockDim;
    tilingData.N = GetStorageDim(xShape, DIM_N);
    tilingData.Cin = GetStorageDim(xShape, DIM_C);
    tilingData.Din = GetStorageDim(xShape, DIM_D);
    tilingData.Hin = GetStorageDim(xShape, DIM_H);
    tilingData.Win = GetStorageDim(xShape, DIM_W);
    tilingData.Cout = GetStorageDim(filterShape, DIM_N);
    tilingData.Kd = GetStorageDim(filterShape, DIM_D);
    tilingData.Kh = GetStorageDim(filterShape, DIM_H);
    tilingData.Kw = GetStorageDim(filterShape, DIM_W);
    tilingData.Dout = GetStorageDim(yShape, DIM_D);
    tilingData.Hout = GetStorageDim(yShape, DIM_H);
    tilingData.Wout = GetStorageDim(yShape, DIM_W);

    const int64_t filterCin = GetStorageDim(filterShape, DIM_C);
    const int64_t outputN = GetStorageDim(yShape, DIM_N);
    const int64_t outputC = GetStorageDim(yShape, DIM_C);
    OP_CHECK_IF(filterCin != tilingData.Cin || outputN != tilingData.N || outputC != tilingData.Cout,
                OP_LOGE(context->GetNodeName(),
                        "Fconv shape mismatch: filter Cin must equal input Cin, output N must equal input N, "
                        "and output C must equal filter Cout."),
                return ge::GRAPH_FAILED);

    const auto* biasShape = context->GetOptionalInputShape(2);
    tilingData.hasBias = biasShape != nullptr;
    if (tilingData.hasBias) {
        const auto* biasDesc = context->GetOptionalInputDesc(2);
        OP_CHECK_IF(biasDesc == nullptr ||
                        (biasDesc->GetDataType() != ge::DT_FLOAT && biasDesc->GetDataType() != dataType) ||
                        biasShape->GetStorageShape().GetDimNum() != 1 ||
                        biasShape->GetStorageShape().GetDim(0) != tilingData.Cout,
                    OP_LOGE(context->GetNodeName(), "Fconv bias must be a vector of length Cout with FLOAT or input dtype."),
                    return ge::GRAPH_FAILED);
        tilingData.biasIsFp32 = biasDesc->GetDataType() == ge::DT_FLOAT;
    }

    const bool isPointwise = tilingData.Kd == 1 && tilingData.Kh == 1 && tilingData.Kw == 1;
    const char* benchmarkStage = std::getenv("FCONV_BENCH_PREPROCESS");
    if (benchmarkStage != nullptr && *benchmarkStage != '\0') {
        if (std::strcmp(benchmarkStage, "input") == 0) tilingData.preprocessBenchmark = 1;
        else if (std::strcmp(benchmarkStage, "weights") == 0) tilingData.preprocessBenchmark = 2;
        else if (std::strcmp(benchmarkStage, "both") == 0) tilingData.preprocessBenchmark = 3;
        else {
            OP_LOGE(context->GetNodeName(), "Invalid FCONV_BENCH_PREPROCESS (input, weights, both).");
            return ge::GRAPH_FAILED;
        }
        OP_CHECK_IF(isPointwise, OP_LOGE(context->GetNodeName(),
                    "Preprocessing benchmark requires non-pointwise convolution."), return ge::GRAPH_FAILED);
    }
    const uint32_t tilingKey = isPointwise ?
        FCONV_POINTWISE_MATMUL_TILING_KEY : FCONV_DIRECT_TILING_KEY;
    OP_CHECK_IF(isPointwise &&
                    (tilingData.N != 1 || tilingData.Din != tilingData.Dout ||
                     tilingData.Hin != tilingData.Hout || tilingData.Win != tilingData.Wout),
                OP_LOGE(context->GetNodeName(),
                        "Fconv pointwise Matmul requires N=1 and identical input/output spatial dimensions."),
                return ge::GRAPH_FAILED);

    // Workspace
    auto *workspaceSizes = context->GetWorkspaceSizes(FCONV_WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
    const int64_t m = tilingData.Cout;
    const int64_t k = tilingData.Cin * tilingData.Kd * tilingData.Kh * tilingData.Kw;
    const int64_t n = tilingData.Dout * tilingData.Hout * tilingData.Wout;

    // User workspace
    // const int64_t coutSize = std::min<int64_t>(128, tilingData.Cout);
    // const int64_t cinSize = std::min<int64_t>(128, tilingData.Cin);
    // const int64_t numDiagRaw = ((512 - 64) * 1024) / (cinSize * tilingData.Wout * static_cast<int64_t>(sizeof(float)));
    // const int64_t numDiag = std::max<int64_t>(1, numDiagRaw);
    // const size_t l1InputElems = static_cast<size_t>(cinSize) * static_cast<size_t>(numDiag) *
    //                             static_cast<size_t>(tilingData.Wout);
    // const size_t l0aElems = static_cast<size_t>(coutSize) * static_cast<size_t>(cinSize);
    // const size_t l0bElems = static_cast<size_t>(cinSize) * static_cast<size_t>(tilingData.Wout);
    // const size_t l0cElems = static_cast<size_t>(coutSize) * static_cast<size_t>(tilingData.Wout);
    // const size_t fconvMode3ScratchSize = (l1InputElems + l0aElems + l0bElems + l0cElems) * sizeof(float) *
    //                                      static_cast<size_t>(requestedBlockDim);




    // User workspace: transposed weights followed by the dtype-specific C0 packed input.
    const size_t weightsBytes = static_cast<size_t>(m) * static_cast<size_t>(k) * elementBytes;
    const size_t weightsAlignedBytes = (weightsBytes + 31u) / 32u * 32u;
    const size_t packedInputBytes = static_cast<size_t>(tilingData.N) *
        static_cast<size_t>(tilingData.Cin) * static_cast<size_t>(tilingData.Din) *
        static_cast<size_t>(tilingData.Hin) * static_cast<size_t>(tilingData.Win) * elementBytes;
    const size_t packedInputAlignedBytes = (packedInputBytes + 31u) / 32u * 32u;
    const size_t usrSize = isPointwise ? 0 : weightsAlignedBytes + packedInputAlignedBytes;
    // System workspace.
    // Report target-platform capacities, not currently free allocation space.
    using CoreMemType = platform_ascendc::CoreMemType;
    ascendcPlatform.GetCoreMemSize(CoreMemType::L1, tilingData.l1Bytes);
    ascendcPlatform.GetCoreMemSize(CoreMemType::L0_A, tilingData.l0aBytes);
    ascendcPlatform.GetCoreMemSize(CoreMemType::L0_B, tilingData.l0bBytes);
    ascendcPlatform.GetCoreMemSize(CoreMemType::L0_C, tilingData.l0cBytes);
    ascendcPlatform.GetCoreMemSize(CoreMemType::UB, tilingData.ubBytes);
    if (!isPointwise) {
        // Mode 3 splits K in two; each K half must still contain complete cube blocks.
        const bool woutIsFractalAligned = tilingData.Wout >= 16 && tilingData.Wout % 16 == 0;
        OP_CHECK_IF(tilingData.N != 1 || tilingData.Cin <= 0 || tilingData.Cout <= 0 ||
                        tilingData.Win <= 0 || tilingData.Wout <= 0 ||
                        tilingData.Kw != 3 ||
                        tilingData.Cin % 32 != 0 || tilingData.Cout % 16 != 0 ||
                        !woutIsFractalAligned ||
                        tilingData.Win > 65535,
                    OP_LOGE(context->GetNodeName(),
                            "Fconv mode 3 requires N=1, Kw=3, Cin multiple of 32, Cout multiple of 16, "
                            "Wout a multiple of 16 and at least 16, and Win at most 65535."),
                    return ge::GRAPH_FAILED);
        const uint64_t tileM = std::min<int64_t>(128, tilingData.Cout);
        const uint64_t tileK = std::min<int64_t>(128u * sizeof(float) / elementBytes, tilingData.Cin);
        constexpr uint64_t tileN = 128;
        OP_CHECK_IF(tileM * tileK * elementBytes > tilingData.l0aBytes ||
                        tileK * tileN * elementBytes > tilingData.l0bBytes ||
                        tilingData.l0cBytes % 2048 != 0 ||
                        tileM * tileN * sizeof(float) > tilingData.l0cBytes / 2 ||
                        tilingData.l1Bytes < 3u * 128u * (128u * sizeof(float) / elementBytes) * elementBytes +
                            tileK * ((static_cast<uint64_t>(tilingData.Win) + 15u) / 16u * 16u) * elementBytes,
                    OP_LOGE(context->GetNodeName(), "Fconv mode 3 tiles do not fit the reported L1/L0 capacities."),
                    return ge::GRAPH_FAILED);
    }
    if (!isPointwise) {
        // Four UB buffers are used by the 16-row TransDataTo5HD packer.
        // One instruction supports at most 255 groups of C0 spatial elements.
        const uint64_t inputSpatial = static_cast<uint64_t>(tilingData.Din) * tilingData.Hin * tilingData.Win;
        OP_CHECK_IF(inputSpatial == 0 || inputSpatial > 0xFFFFFFFFull / elementBytes,
                    OP_LOGE(context->GetNodeName(), "Fconv input plane is too large for the packed-input DMA stride."),
                    return ge::GRAPH_FAILED);
        const uint64_t packSpatialFromUb = tilingData.ubBytes /
            (4u * 16u * elementBytes) / c0 * c0;
        tilingData.inputPackSpatialTile = static_cast<uint32_t>(
            std::min<uint64_t>(std::min<uint64_t>(packSpatialFromUb, 255u * c0),
                               (inputSpatial + c0 - 1u) / c0 * c0));
        tilingData.inputPackSpatialTile = GetPreprocessTile(
            "FCONV_PACK_SPATIAL_TILE", tilingData.inputPackSpatialTile, static_cast<uint32_t>(c0));
        OP_CHECK_IF(tilingData.inputPackSpatialTile == 0,
                    OP_LOGE(context->GetNodeName(), "UB capacity is unavailable or too small for input packing."),
                    return ge::GRAPH_FAILED);
        // After the input packer's TPipe reset, the weight transpose can reuse the
        // full UB: two input buffers + two output buffers per AIV. Start with 128
        // channel rows; tap pitch is one 32-byte C0 block.
        const uint64_t transposeBytesPerTap = 4u * 128u * elementBytes;
        const uint64_t weightTaps = static_cast<uint64_t>(tilingData.Kd) * tilingData.Kh * tilingData.Kw;
        const uint64_t alignedTaps = (weightTaps + c0 - 1u) / c0 * c0;
        const uint64_t tapsFromUb = tilingData.ubBytes / transposeBytesPerTap / c0 * c0;
        tilingData.weightTransposeTapTile = static_cast<uint32_t>(
            std::min<uint64_t>(std::min<uint64_t>(tapsFromUb, alignedTaps), 255u * c0));
        OP_CHECK_IF(weightTaps > 1 && tilingData.weightTransposeTapTile == 0,
                    OP_LOGE(context->GetNodeName(), "UB capacity is unavailable or too small for weight transpose."),
                    return ge::GRAPH_FAILED);
        // Expand the channel tile to use the remaining UB on each AIV. Keep
        // 16-row transpose alignment and DataCopyPad's 4095-block limit.
        if (tilingData.weightTransposeTapTile > 0) {
            const uint64_t channelPairs = static_cast<uint64_t>(tilingData.Cout) * tilingData.Cin;
            const uint64_t channelsFromUb = tilingData.ubBytes /
                (4u * elementBytes * tilingData.weightTransposeTapTile) / 16u * 16u;
            tilingData.weightTransposeChannelTile = static_cast<uint32_t>(
                std::min<uint64_t>(std::min<uint64_t>(channelsFromUb, 4080u),
                                   (channelPairs + 15u) / 16u * 16u));
        }
        // Experimental branch default: contiguous input DMA for 16-bit 3x3x3
        // filters. FP32 can opt in; retain its original default until measured.
        const char* transposeMode = std::getenv("FCONV_WEIGHT_TRANSPOSE");
        const bool gatherSupported = weightTaps == 27;
        bool useGather = elementBytes == 2 && gatherSupported;
        bool fullOffsetTable = false;
        if (transposeMode != nullptr && *transposeMode != '\0') {
            if (std::strcmp(transposeMode, "baseline") == 0) useGather = false;
            else if (std::strcmp(transposeMode, "gather") == 0 ||
                     std::strcmp(transposeMode, "gather-table") == 0) {
                OP_CHECK_IF(!gatherSupported, OP_LOGE(context->GetNodeName(),
                    "Gather weight transpose requires 27-tap weights."), return ge::GRAPH_FAILED);
                useGather = true;
                fullOffsetTable = std::strcmp(transposeMode, "gather-table") == 0;
            } else {
                OP_LOGE(context->GetNodeName(), "Invalid FCONV_WEIGHT_TRANSPOSE (baseline, gather, gather-table).");
                return ge::GRAPH_FAILED;
            }
        }
        if (useGather) {
            // Two raw + two output tiles, plus one reusable uint32 offset row.
            const uint64_t bytesPerChannel = 4u * weightTaps * elementBytes +
                (fullOffsetTable ? weightTaps : 1u) * sizeof(uint32_t);
            const uint64_t channelsFromUb = tilingData.ubBytes / bytesPerChannel / 16u * 16u;
            const uint64_t channelPairs = static_cast<uint64_t>(tilingData.Cout) * tilingData.Cin;
            // Gather's count wrapper uses an 8-bit repeat count: 128 elements
            // per repeat for 16-bit data, but only 64 for FP32/uint32 storage.
            const uint64_t maxGatherElements = 255u * (256u / elementBytes);
            tilingData.weightTransposeChannelTile = static_cast<uint32_t>(
                std::min<uint64_t>(std::min<uint64_t>(channelsFromUb,
                                      fullOffsetTable ? (maxGatherElements / weightTaps / 16u * 16u) : 4080u),
                                   (channelPairs + 15u) / 16u * 16u));
            tilingData.weightTransposeMode = fullOffsetTable ? 2 : 1;
        }
        tilingData.weightTransposeChannelTile = GetPreprocessTile(
            "FCONV_TRANSPOSE_CHANNEL_TILE", tilingData.weightTransposeChannelTile, 16);
        OP_CHECK_IF(tilingData.weightTransposeChannelTile == 0,
                    OP_LOGE(context->GetNodeName(), "UB too small for weight transpose."), return ge::GRAPH_FAILED);
        if (std::getenv("FCONV_PREPROCESS_REPORT") != nullptr) {
            std::printf("Fconv preprocessing config: mode=%u input_tile=%u weight_tile=%u\n",
                        tilingData.weightTransposeMode, tilingData.inputPackSpatialTile,
                        tilingData.weightTransposeChannelTile);
        }
    }
    const struct {
        CoreMemType type;
        const char* name;
    } memories[] = {
        {CoreMemType::L0_A, "L0A"},
        {CoreMemType::L0_B, "L0B"},
        {CoreMemType::L0_C, "L0C"},
        {CoreMemType::L1, "L1"},
        {CoreMemType::L2, "L2 cache"},
        {CoreMemType::UB, "UB"},
        {CoreMemType::HBM, "HBM (GM)"},
        {CoreMemType::FB, "Fixpipe buffer"},
        {CoreMemType::BT, "Bias table"},
    };
    for (const auto& memory : memories) {
        uint64_t bytes = 0;
        ascendcPlatform.GetCoreMemSize(memory.type, bytes);
        // if (bytes == 0) {
        //     std::printf("[Fconv] %-14s: 0 bytes reported (unavailable or unsupported)\n", memory.name);
        // } else {
        //     std::printf("[Fconv] %-14s: %llu bytes (%.2f KiB, %.2f MiB)\n",
        //                 memory.name, static_cast<unsigned long long>(bytes),
        //                 static_cast<double>(bytes) / 1024.0,
        //                 static_cast<double>(bytes) / (1024.0 * 1024.0));
        // }
    }
    const size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    // Total workspace allocated by the framework.
    workspaceSizes[0] = usrSize + sysWorkspaceSize;



    if (isPointwise && tilingData.hasBias) {
        matmul_tiling::MultiCoreMatmulTiling mmTilingApi(ascendcPlatform);
        const int64_t baseM = std::min<int64_t>(128, (m + 15) / 16 * 16);
        const int64_t baseN = std::min<int64_t>(128, (n + 15) / 16 * 16);
        mmTilingApi.SetDim(1);
        mmTilingApi.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmulDataType);
        mmTilingApi.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmulDataType);
        mmTilingApi.SetCType(matmul_tiling::TPosition::CO1, matmul_tiling::CubeFormat::NZ,
                            matmul_tiling::DataType::DT_FLOAT);
        mmTilingApi.SetOrgShape(m, n, k);
        mmTilingApi.SetShape(m, n, k);
        mmTilingApi.SetSingleShape(baseM, baseN, k);
        mmTilingApi.SetFixSplit(baseM, baseN);
        mmTilingApi.EnableBias(false); // We seed the M-axis bias in user-managed L0C.
        mmTilingApi.SetBufferSpace(static_cast<int64_t>(tilingData.l1Bytes) - 4096, -1, -1);
        OP_CHECK_IF(mmTilingApi.GetTiling(tilingData.mmTiling) == -1 ||
                        tilingData.mmTiling.baseM != baseM || tilingData.mmTiling.baseN != baseN ||
                        tilingData.mmTiling.singleCoreM != baseM || tilingData.mmTiling.singleCoreN != baseN,
                    OP_LOGE(context->GetNodeName(), "Fconv bias Matmul requires one base tile per iteration."),
                    return ge::GRAPH_FAILED);
        blockDim = std::min<int64_t>(requestedBlockDim, ((m + baseM - 1) / baseM) * ((n + baseN - 1) / baseN));
    } else if (isPointwise) {
        matmul_tiling::MultiCoreMatmulTiling mmTilingApi(ascendcPlatform);
        mmTilingApi.SetDim(requestedBlockDim);
        mmTilingApi.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                            matmulDataType);
        mmTilingApi.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                            matmulDataType);
        mmTilingApi.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                            matmulDataType);
        mmTilingApi.SetOrgShape(m, n, k);
        mmTilingApi.SetShape(m, n, k);
        mmTilingApi.EnableBias(false);
        mmTilingApi.SetBufferSpace(-1, -1, -1);

        // Match the MDL template used by the kernel and traverse M first so a
        // B tile remains reusable while successive output-channel tiles are
        // computed. This is important because B is the large operand for a
        // pointwise convolution with a wide spatial dimension.
        const matmul_tiling::MatmulConfigParams mmConfig(
            1, false, matmul_tiling::ScheduleType::INNER_PRODUCT,
            matmul_tiling::MatrixTraverse::FIRSTM, false);
        mmTilingApi.SetMatmulConfigParams(mmConfig);
        OP_CHECK_IF(mmTilingApi.SetTraverse(matmul_tiling::MatrixTraverse::FIRSTM) == -1,
                    OP_LOGE(context->GetNodeName(), "Fconv pointwise Matmul traversal setup failed."),
                    return ge::GRAPH_FAILED);

        // For a very wide B matrix, splitting both M and N makes every M
        // partition reread a large part of B. Keep all M rows on each AIC and
        // distribute disjoint, aligned N ranges instead. A is much smaller and
        // can be served efficiently through L2 while B is read only once.
        const bool useWideNSplit = n >= FCONV_WIDE_N_THRESHOLD &&
            n / FCONV_WIDE_N_TO_M_RATIO >= m;
        if (useWideNSplit) {
            const int64_t nPerCore = (n + requestedBlockDim - 1) / requestedBlockDim;
            const int64_t alignedNPerCore =
                (nPerCore + FCONV_MATMUL_N_ALIGNMENT - 1) /
                FCONV_MATMUL_N_ALIGNMENT * FCONV_MATMUL_N_ALIGNMENT;
            OP_CHECK_IF(mmTilingApi.SetSingleShape(m, alignedNPerCore, k) == -1,
                        OP_LOGE(context->GetNodeName(), "Fconv wide-N Matmul core split setup failed."),
                        return ge::GRAPH_FAILED);
        }
        OP_CHECK_IF(mmTilingApi.GetTiling(tilingData.mmTiling) == -1,
                    OP_LOGE(context->GetNodeName(), "Fconv pointwise Matmul tiling generation failed."),
                    return ge::GRAPH_FAILED);
        blockDim = tilingData.mmTiling.usedCoreNum;
        OP_CHECK_IF(blockDim == 0 || blockDim > requestedBlockDim,
                    OP_LOGE(context->GetNodeName(), "Fconv pointwise Matmul produced an invalid core count."),
                    return ge::GRAPH_FAILED);
        OP_LOGI(context->GetNodeName(),
                "Fconv pointwise Matmul tiling: wideN=%d usedCore=%d single=(%d,%d,%d) "
                "base=(%d,%d,%d) step=(%d,%d,%d,%d) depth=(%d,%d)",
                static_cast<int32_t>(useWideNSplit),
                static_cast<int32_t>(tilingData.mmTiling.usedCoreNum),
                static_cast<int32_t>(tilingData.mmTiling.singleCoreM),
                static_cast<int32_t>(tilingData.mmTiling.singleCoreN),
                static_cast<int32_t>(tilingData.mmTiling.singleCoreK),
                static_cast<int32_t>(tilingData.mmTiling.baseM),
                static_cast<int32_t>(tilingData.mmTiling.baseN),
                static_cast<int32_t>(tilingData.mmTiling.baseK),
                static_cast<int32_t>(tilingData.mmTiling.stepM),
                static_cast<int32_t>(tilingData.mmTiling.stepN),
                static_cast<int32_t>(tilingData.mmTiling.stepKa),
                static_cast<int32_t>(tilingData.mmTiling.stepKb),
                static_cast<int32_t>(tilingData.mmTiling.depthA1),
                static_cast<int32_t>(tilingData.mmTiling.depthB1));
    }
    tilingData.tileNum = blockDim;

    auto *rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    OP_CHECK_IF(rawTilingData->GetCapacity() < sizeof(FconvTilingData),
                OP_LOGE(context->GetNodeName(), "Fconv tiling buffer is too small."),
                return ge::GRAPH_FAILED);
    std::memcpy(rawTilingData->GetData(), &tilingData, sizeof(FconvTilingData));
    rawTilingData->SetDataSize(sizeof(FconvTilingData));

    context->SetBlockDim(blockDim);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForFconv([[maybe_unused]] gert::TilingParseContext* context)
{
    printf("[DEBUG] %s:%d Entered TilingParseForFconv\n", __FILE__, __LINE__);
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(Fconv).Tiling(FconvTilingFunc).TilingParse<FconvCompileInfo>(TilingParseForFconv);
} // namespace optiling
