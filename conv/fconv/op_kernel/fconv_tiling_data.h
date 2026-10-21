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
 * \file fconv_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __FCONV_TILLING_DATA_H__
#define __FCONV_TILLING_DATA_H__

#include "kernel_tiling.h"

struct FconvTilingData {
    uint32_t hasBias;
    uint32_t biasIsFp32; // Runtime descriptor selects FP32 vs matching input/output storage.
    int64_t totalLength;
    int64_t tileNum;
    int64_t N;
    int64_t Cin;
    int64_t Din;
    int64_t Hin;
    int64_t Win;
    int64_t Cout;
    int64_t Kd;
    int64_t Kh;
    int64_t Kw;
    int64_t Dout;
    int64_t Hout;
    int64_t Wout;
    AscendC::tiling::TCubeTiling mmTiling;
    // Target-platform capacities in bytes, populated by host tiling.
    uint64_t l1Bytes;
    uint64_t l0aBytes;
    uint64_t l0bBytes;
    uint64_t l0cBytes;
    uint64_t ubBytes;
    uint32_t inputPackSpatialTile;
    uint32_t weightTransposeTapTile;
    uint32_t weightTransposeChannelTile;
    uint32_t weightTransposeMode; // 0: vnchwconv; 1: row Gather; 2: full-table Gather.
    uint32_t preprocessBenchmark; // 0: convolution, 1: input, 2: weights, 3: both (no convolution).
};
#endif
