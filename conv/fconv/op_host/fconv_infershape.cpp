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
 * \file fconv_infer.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr size_t FCONV_DIM_NUM = 5;
static constexpr size_t DIM_N = 0;
static constexpr size_t DIM_C = 1;
static constexpr size_t DIM_D = 2;
static constexpr size_t DIM_H = 3;
static constexpr size_t DIM_W = 4;

static ge::graphStatus InferShapeFconv(gert::InferShapeContext* context)
{
    printf("[DEBUG] %s:%d Entered InferShapeFconv\n", __FILE__, __LINE__);
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeFconv");

    // get input shapes
    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    const gert::Shape* filterShape = context->GetInputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, filterShape);

    // get output shapes
    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    OP_CHECK_IF(xShape->GetDimNum() != FCONV_DIM_NUM || filterShape->GetDimNum() != FCONV_DIM_NUM,
                OP_LOGE(context->GetNodeName(), "Fconv expects 5D input/filter tensors."),
                return GRAPH_FAILED);

    const int64_t inputChannels = xShape->GetDim(DIM_C);
    const int64_t filterInChannels = filterShape->GetDim(DIM_C);
    const int64_t kernelD = filterShape->GetDim(DIM_D);
    const int64_t kernelH = filterShape->GetDim(DIM_H);
    const int64_t kernelW = filterShape->GetDim(DIM_W);

    OP_CHECK_IF(inputChannels != filterInChannels || kernelD <= 0 || kernelH <= 0 || kernelW <= 0,
                OP_LOGE(context->GetNodeName(), "Invalid Fconv channel/kernel shape."),
                return GRAPH_FAILED);

    const int64_t outD = xShape->GetDim(DIM_D) - kernelD + 1;
    const int64_t outH = xShape->GetDim(DIM_H) - kernelH + 1;
    const int64_t outW = xShape->GetDim(DIM_W) - kernelW + 1;
    OP_CHECK_IF(outD <= 0 || outH <= 0 || outW <= 0,
                OP_LOGE(context->GetNodeName(), "Computed Fconv output shape is invalid."),
                return GRAPH_FAILED);

    yShape->SetDimNum(FCONV_DIM_NUM);
    yShape->SetDim(DIM_N, xShape->GetDim(DIM_N));
    yShape->SetDim(DIM_C, filterShape->GetDim(DIM_N));
    yShape->SetDim(DIM_D, outD);
    yShape->SetDim(DIM_H, outH);
    yShape->SetDim(DIM_W, outW);

    OP_LOGD(context->GetNodeName(), "End to do InferShapeFconv");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Fconv).InferShape(InferShapeFconv);
} // namespace ops
