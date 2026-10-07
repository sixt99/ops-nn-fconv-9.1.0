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
 * \file test_aclnn_fconv.cpp
 * \brief
 */
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_convolution.h"
#include "aclnn_fconv.h"
#include <iostream>
#include <sstream>
#include <string>
#include <random>
#include <cmath>
#include <vector>
#include <cstdint>
#include "mstx/ms_tools_ext.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)
#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)
#define ACL_CHECK(x)                                        \
    do {                                                    \
        auto __ret = (x);                                   \
        if (__ret != ACL_SUCCESS) {                         \
            LOG_PRINT("%s failed. ERROR: %d\n", #x, __ret); \
            exit(1);                                        \
        }                                                   \
    } while (0)

// aclnn cubeMathType=3 (USE_HF32): force FP32 convolution inputs through HF32.
constexpr int8_t kCubeMathTypeUseHf32 = 3;

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}
int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，资源初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}
template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_NCDHW, shape.data(),
        shape.size(), *deviceAddr);
    return 0;
}
void Finalize(int32_t deviceId, aclrtStream& stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

int executeBaselineConvolution(
    aclTensor* input, aclTensor* weight, aclTensor* golden, aclIntArray* strides, aclIntArray* pads,
    aclIntArray* dilations, aclIntArray* outPads, const std::vector<int64_t>& shapeResult,
    aclrtStream& stream)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // Use explicit HF32 for an apples-to-apples comparison with FConv's HF32 MMADs.
    auto ret = aclnnConvolutionGetWorkspaceSize(
        input, weight, nullptr, strides, pads, dilations,
        false, // transposed
        outPads,
        1, // groups
        golden,
        kCubeMathTypeUseHf32,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvolutionGetWorkspaceSize failed. ERROR: %d\n", ret);
                   return ret);

    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    uint64_t runtimeWorkspaceSize = (workspaceSize == 0) ? 1 : workspaceSize;

    if (runtimeWorkspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, runtimeWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }

    ret = aclnnConvolution(workspaceAddr, runtimeWorkspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvolution failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    return ACL_SUCCESS;
}

int aclnnFconvTest(
    std::vector<int64_t> shapeInput, std::vector<int64_t> shapeWeight, std::vector<int64_t> shapeResult,
    aclrtStream& stream)
{
    aclError ret = ACL_SUCCESS;
    // [SIXTE]
    aclrtEvent startEvent{nullptr};
    aclrtEvent stopEvent{nullptr};
    // ACL_CHECK(aclrtCreateEvent(&startEvent));
    // ACL_CHECK(aclrtCreateEvent(&stopEvent));
    ACL_CHECK(aclrtCreateEventWithFlag(&startEvent, ACL_EVENT_TIME_LINE));
    ACL_CHECK(aclrtCreateEventWithFlag(&stopEvent, ACL_EVENT_TIME_LINE));
    // 2. 构造输入与输出，需要根据API的接口自定义构造

    void* deviceDataA = nullptr;
    void* deviceDataB = nullptr;
    void* deviceDataResult = nullptr;
    void* deviceDataGolden = nullptr;
    aclTensor* input = nullptr;
    aclTensor* weight = nullptr;
    aclTensor* result = nullptr;
    aclTensor* golden = nullptr;

    // ----- Fill with 1s -----
    // std::vector<float> inputData(GetShapeSize(shapeInput), 1);
    // std::vector<float> weightData(GetShapeSize(shapeWeight), 1);
    // std::vector<float> outputData(GetShapeSize(shapeResult), 0.0f);
    // std::vector<float> goldenData(GetShapeSize(shapeResult), 0.0f);
    
    // ----- Random fill -----
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> inputData(GetShapeSize(shapeInput));
    for (auto& v : inputData) {
        v = dist(gen);
    }
    std::vector<float> weightData(GetShapeSize(shapeWeight));
    for (auto& v : weightData) {
        v = dist(gen);
    }
    std::vector<float> outputData(GetShapeSize(shapeResult), 0.0f);
    std::vector<float> goldenData(GetShapeSize(shapeResult), 0.0f);

    // ----- Successive fill -----
    // std::vector<float> inputData(GetShapeSize(shapeInput));
    // std::vector<float> weightData(GetShapeSize(shapeWeight));
    // for (int i = 0; i < GetShapeSize(shapeInput); ++i) inputData[i] = i;
    // for (int i = 0; i < GetShapeSize(shapeWeight); ++i) weightData[i] = i;
    // std::vector<float> outputData(GetShapeSize(shapeResult), 0.0f);
    // std::vector<float> goldenData(GetShapeSize(shapeResult), 0.0f);

    // 创建input aclTensor
    ret = CreateAclTensor(inputData, shapeInput, &deviceDataA, aclDataType::ACL_FLOAT, &input);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> inputTensorPtr(input, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> deviceDataAPtr(deviceDataA, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建weight aclTensor
    ret = CreateAclTensor(weightData, shapeWeight, &deviceDataB, aclDataType::ACL_FLOAT, &weight);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> weightTensorPtr(weight, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> deviceDataBPtr(deviceDataB, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建out aclTensor
    ret = CreateAclTensor(outputData, shapeResult, &deviceDataResult, aclDataType::ACL_FLOAT, &result);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> outputTensorPtr(result, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> deviceDataResultPtr(deviceDataResult, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建golden aclTensor
    ret = CreateAclTensor(goldenData, shapeResult, &deviceDataGolden, aclDataType::ACL_FLOAT, &golden);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> goldenTensorPtr(golden, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> deviceDataGoldenPtr(deviceDataGolden, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Strides, Pads, OutPads, and Dilations (simplest case by default)
    std::vector<int64_t> convStrides;
    std::vector<int64_t> convPads;
    std::vector<int64_t> convOutPads;
    std::vector<int64_t> convDilations;
    convStrides = {1, 1, 1};
    convPads = {0, 0, 0};
    convOutPads = {0, 0, 0};
    convDilations = {1, 1, 1};
    aclIntArray* strides = aclCreateIntArray(convStrides.data(), 3);
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray*)> stridesPtr(strides, aclDestroyIntArray);
    CHECK_RET(strides != nullptr, return ACL_ERROR_INTERNAL_ERROR);
    aclIntArray* pads = aclCreateIntArray(convPads.data(), 3);
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray*)> padsPtr(pads, aclDestroyIntArray);
    CHECK_RET(pads != nullptr, return ACL_ERROR_INTERNAL_ERROR);
    aclIntArray* outPads = aclCreateIntArray(convOutPads.data(), 3);
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray*)> outPadsPtr(outPads, aclDestroyIntArray);
    CHECK_RET(outPads != nullptr, return ACL_ERROR_INTERNAL_ERROR);
    aclIntArray* dilations = aclCreateIntArray(convDilations.data(), 3);
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray*)> dilationsPtr(dilations, aclDestroyIntArray);
    CHECK_RET(dilations != nullptr, return ACL_ERROR_INTERNAL_ERROR);

    int64_t N = shapeInput[0];
    int64_t Cin = shapeInput[1];
    int64_t Cout = shapeWeight[0];
    int64_t Kd = shapeWeight[2];
    int64_t Kh = shapeWeight[3];
    int64_t Kw = shapeWeight[4];
    int64_t Dout = shapeResult[2];
    int64_t Hout = shapeResult[3];
    int64_t Wout = shapeResult[4];

    const int64_t gemmM = Cout;
    const int64_t gemmN = N * Dout * Hout * Wout;
    const int64_t gemmK = Cin * Kd * Kh * Kw;
    printf("m, n, k: %ld, %ld, %ld\n", gemmM, gemmN, gemmK);

    constexpr int kNumIters = 3;
    for (int iter = 0; iter < kNumIters; iter++) {
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor;
        // 调用aclnnConvolution第一段接口

        // ret = aclnnConvolutionGetWorkspaceSize(input, weight, nullptr, strides, pads, dilations, false, outPads, 1, result,
        //                                    1, &workspaceSize, &executor);
        ret = aclnnFconvGetWorkspaceSize(input, weight, result, &workspaceSize, &executor);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFconvGetWorkspaceSize failed. ERROR: %d\n", ret);
                       return ret);

        // 根据第一段接口计算出的workspaceSize申请device内存
        void* workspaceAddr = nullptr;
        std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
        uint64_t runtimeWorkspaceSize = workspaceSize == 0 ? 1 : workspaceSize;
        if (runtimeWorkspaceSize > static_cast<uint64_t>(0)) {
            ret = aclrtMalloc(&workspaceAddr, runtimeWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
            workspaceAddrPtr.reset(workspaceAddr);
        }

        // 调用aclnnConvolution第二段接口
        if (iter == kNumIters - 1)
            ACL_CHECK(aclrtRecordEvent(startEvent, stream));
        // ret = aclnnConvolution(workspaceAddr, workspaceSize, executor, stream);
        ret = aclnnFconv(workspaceAddr, runtimeWorkspaceSize, executor, stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvolution failed. ERROR: %d\n", ret); return ret);
        if (iter == kNumIters - 1)
            ACL_CHECK(aclrtRecordEvent(stopEvent, stream));
        // 4. （固定写法）同步等待任务执行结束
        ret = aclrtSynchronizeStream(stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
        // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
        auto size = GetShapeSize(shapeResult);
        std::vector<float> resultData(size, 0);
        ret = aclrtMemcpy(
            resultData.data(), resultData.size() * sizeof(resultData[0]), deviceDataResult, size * sizeof(float),
            ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
                       return ret);
        // for (int64_t i = 0; i < size; i++) {
        //     LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
        // }
        if (iter == kNumIters - 1) {
            float elapsedMs = 0.0f;
            ACL_CHECK(aclrtEventElapsedTime(&elapsedMs, startEvent, stopEvent));

            double tflops = 2.0 * N * Cout * Dout * Hout * Wout * Cin * Kd * Kh * Kw / 1e12;

            std::cout << "Convolution3d time: " << elapsedMs << " ms" << std::endl;
            std::cout << "TFLOPs per sec.: " << (tflops / elapsedMs * 1e3) << " TFLOP/s" << std::endl;

            // ---- Correctness check against standard Convolution ----
            ret = executeBaselineConvolution(
                input, weight, golden, strides, pads, dilations, outPads, shapeResult, stream);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("executeBaselineConvolution failed. ERROR: %d\n", ret);
                           return ret);

            // Compare result vs golden on host
            std::vector<float> goldenHost(size, 0.0f);
            ret = aclrtMemcpy(
                goldenHost.data(), size * sizeof(float), deviceDataGolden, size * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy golden from device to host failed. ERROR: %d\n", ret);
                           return ret);

            const float atol = 1e-3f;
            const float rtol = 1e-3f;
            int64_t match = 0;
            int64_t mismatch = 0;
            int64_t zeros_mismatch = 0;
            for (int64_t i = 0; i < size; ++i) {
                float a = resultData[i];
                float b = goldenHost[i];
                float diff = std::fabs(a - b);
                if (diff > atol + rtol * std::fabs(b)) {
                    if (mismatch < 50) { // print only a few
                        LOG_PRINT("Mismatch at %ld: fconv=%.6f  baseline=%.6f  diff=%.6f\n", i, a, b, diff);
                    }
                    const float zero_tol = 1e-6f;
                    if (std::fabs(a) < zero_tol) {
                        ++zeros_mismatch;
                    }
                    ++mismatch;
                } else {
                    ++match;
                }
            }
            if (mismatch == 0) {
                std::cout << "Correctness check PASSED" << std::endl;
            } else {
                std::cout << "Correctness check FAILED (" << mismatch << " mismatches, " << match
                        << " matches, " << zeros_mismatch << " zero-mismatches)" << std::endl;
            }
            ret = aclrtSynchronizeStream(stream);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
        }
    }
    ACL_CHECK(aclrtDestroyEvent(startEvent));
    ACL_CHECK(aclrtDestroyEvent(stopEvent));
    return ACL_SUCCESS;
}

// Parses a comma-separated string like "1,128,258,258" into a vector<int64_t>
std::vector<int64_t> ParseShape(const std::string& s)
{
    std::vector<int64_t> result;
    std::stringstream ss(s);
    std::string token;
    while (std::getline(ss, token, ',')) {
        result.push_back(std::stoll(token));
    }
    return result;
}

void PrintShape(const std::string& name, const std::vector<int64_t>& shape)
{
    std::cout << name << " = {";
    for (size_t i = 0; i < shape.size(); ++i) {
        std::cout << shape[i] << (i + 1 < shape.size() ? ", " : "");
    }
    std::cout << "}\n";
}

int main(int argc, char** argv)
{
    std::vector<int64_t> shapeInput = {1,128,10,10,66};
    std::vector<int64_t> shapeWeight = {512,128,3,3,3};
    std::vector<int64_t> shapeResult = {1,512,8,8,64};


    // <inputShape> <weightShape> <resultShape>
    if (argc >= 4) {
        shapeInput = ParseShape(argv[1]);
        shapeWeight = ParseShape(argv[2]);
        shapeResult = ParseShape(argv[3]);
    } else if (argc > 1 && argc != 4) {
        std::cerr << "Usage: " << argv[0] << " <N,C,D,H,W> <Cout,Cin,Kd,Kh,Kw> <N,Cout,Dout,Hout,Wout>\n"
                  << "Using defaults instead.\n";
    }

    PrintShape("shapeInput ", shapeInput);
    PrintShape("shapeWeight", shapeWeight);
    PrintShape("shapeResult", shapeResult);

    if (shapeInput.size() != 5 || shapeWeight.size() != 5 || shapeResult.size() != 5) {
        std::cerr << "Fconv requires five dimensions for input, weights, and output.\n"
                  << "Expected: N,C,D,H,W; Cout,Cin,Kd,Kh,Kw; N,Cout,Dout,Hout,Wout.\n";
        return 1;
    }

    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    ret = aclnnFconvTest(shapeInput, shapeWeight, shapeResult, stream);
    // The test's local smart pointers must free device resources before reset.
    Finalize(deviceId, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFconvTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
