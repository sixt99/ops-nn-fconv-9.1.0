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
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include "catlass_benchmark.hpp"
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
constexpr int8_t kCubeMathTypeKeepDtype = 0;

uint16_t FloatToBf16(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

float Bf16ToFloat(uint16_t value)
{
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

uint16_t FloatToFp16(float value)
{
    return aclFloatToFloat16(value);
}

float Fp16ToFloat(uint16_t value)
{
    return aclFloat16ToFloat(value);
}

template <typename T>
T EncodeValue(float value, aclDataType dataType)
{
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else {
        return dataType == ACL_BF16 ? FloatToBf16(value) : FloatToFp16(value);
    }
}

template <typename T>
float DecodeValue(T value, aclDataType dataType)
{
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else {
        return dataType == ACL_BF16 ? Bf16ToFloat(value) : Fp16ToFloat(value);
    }
}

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
    aclTensor** tensor, aclFormat format = aclFormat::ACL_FORMAT_NCDHW)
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
        shape.data(), shape.size(), dataType, strides.data(), 0, format, shape.data(),
        shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, return ACL_ERROR_INTERNAL_ERROR);
    return 0;
}
void Finalize(int32_t deviceId, aclrtStream& stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

int executeBaselineConvolution(
    aclTensor* input, aclTensor* weight, aclTensor* bias, aclTensor* golden, aclIntArray* strides, aclIntArray* pads,
    aclIntArray* dilations, aclIntArray* outPads, const std::vector<int64_t>& shapeResult,
    aclrtStream& stream, aclDataType dataType, float* elapsedMs)
{
    constexpr int kNumIters = 3;
    aclrtEvent startEvent{nullptr};
    aclrtEvent stopEvent{nullptr};
    ACL_CHECK(aclrtCreateEventWithFlag(&startEvent, ACL_EVENT_TIME_LINE));
    ACL_CHECK(aclrtCreateEventWithFlag(&stopEvent, ACL_EVENT_TIME_LINE));

    for (int iter = 0; iter < kNumIters; ++iter) {
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;

        // Use explicit HF32 for an apples-to-apples comparison with FConv's HF32 MMADs.
        auto ret = aclnnConvolutionGetWorkspaceSize(
            input, weight, bias, strides, pads, dilations,
            false, // transposed
            outPads,
            1, // groups
            golden,
            dataType == ACL_FLOAT ? kCubeMathTypeUseHf32 : kCubeMathTypeKeepDtype,
            &workspaceSize, &executor);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvolutionGetWorkspaceSize failed. ERROR: %d\n", ret);
                       return ret);

        void* workspaceAddr = nullptr;
        std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
        const uint64_t runtimeWorkspaceSize = (workspaceSize == 0) ? 1 : workspaceSize;
        ret = aclrtMalloc(&workspaceAddr, runtimeWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddrPtr.reset(workspaceAddr);

        if (iter == kNumIters - 1) {
            ACL_CHECK(aclrtRecordEvent(startEvent, stream));
        }
        ret = aclnnConvolution(workspaceAddr, runtimeWorkspaceSize, executor, stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvolution failed. ERROR: %d\n", ret); return ret);
        if (iter == kNumIters - 1) {
            ACL_CHECK(aclrtRecordEvent(stopEvent, stream));
        }

        ret = aclrtSynchronizeStream(stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    }

    ACL_CHECK(aclrtEventElapsedTime(elapsedMs, startEvent, stopEvent));
    ACL_CHECK(aclrtDestroyEvent(startEvent));
    ACL_CHECK(aclrtDestroyEvent(stopEvent));

    return ACL_SUCCESS;
}

template <typename T>
int aclnnFconvTest(
    std::vector<int64_t> shapeInput, std::vector<int64_t> shapeWeight, std::vector<int64_t> shapeResult,
    aclrtStream& stream, aclDataType dataType, bool useBias, bool matchingBias, bool zeroInput, bool runCatlass)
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
    std::vector<T> inputData(GetShapeSize(shapeInput));
    for (auto& v : inputData) {
        v = EncodeValue<T>(zeroInput ? 0.0f : dist(gen), dataType);
    }
    std::vector<T> weightData(GetShapeSize(shapeWeight));
    for (auto& v : weightData) {
        v = EncodeValue<T>(dist(gen), dataType);
    }
    std::vector<T> outputData(GetShapeSize(shapeResult), EncodeValue<T>(0.0f, dataType));
    std::vector<T> goldenData(GetShapeSize(shapeResult), EncodeValue<T>(0.0f, dataType));

    // ----- Successive fill -----
    // std::vector<float> inputData(GetShapeSize(shapeInput));
    // std::vector<float> weightData(GetShapeSize(shapeWeight));
    // for (int i = 0; i < GetShapeSize(shapeInput); ++i) inputData[i] = i;
    // for (int i = 0; i < GetShapeSize(shapeWeight); ++i) weightData[i] = i;
    // std::vector<float> outputData(GetShapeSize(shapeResult), 0.0f);
    // std::vector<float> goldenData(GetShapeSize(shapeResult), 0.0f);

    // 创建input aclTensor
    ret = CreateAclTensor(inputData, shapeInput, &deviceDataA, dataType, &input);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> inputTensorPtr(input, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> deviceDataAPtr(deviceDataA, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建weight aclTensor
    ret = CreateAclTensor(weightData, shapeWeight, &deviceDataB, dataType, &weight);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> weightTensorPtr(weight, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> deviceDataBPtr(deviceDataB, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建out aclTensor
    ret = CreateAclTensor(outputData, shapeResult, &deviceDataResult, dataType, &result);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> outputTensorPtr(result, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> deviceDataResultPtr(deviceDataResult, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建golden aclTensor
    ret = CreateAclTensor(goldenData, shapeResult, &deviceDataGolden, dataType, &golden);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> goldenTensorPtr(golden, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> deviceDataGoldenPtr(deviceDataGolden, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Bias values are exactly representable in all three dtypes. The native
    // reference uses FP32 bias, including for BF16 input on 910B.
    void* deviceBias = nullptr;
    aclTensor* bias = nullptr;
    aclTensor* referenceBias = nullptr;
    void* deviceReferenceBias = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> deviceReferenceBiasPtr(nullptr, aclrtFree);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> referenceBiasTensorPtr(nullptr, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> deviceBiasPtr(nullptr, aclrtFree);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> biasTensorPtr(nullptr, aclDestroyTensor);
    if (useBias) {
        std::vector<float> biasData(shapeWeight[0]);
        for (size_t channel = 0; channel < biasData.size(); ++channel) {
            biasData[channel] = (static_cast<int>(channel % 17) - 8) / 8.0f;
        }
        if (matchingBias && dataType != ACL_FLOAT) {
            std::vector<T> typedBias(biasData.size());
            for (size_t channel = 0; channel < biasData.size(); ++channel) {
                typedBias[channel] = EncodeValue<T>(biasData[channel], dataType);
            }
            ret = CreateAclTensor(typedBias, {shapeWeight[0]}, &deviceBias, dataType, &bias, ACL_FORMAT_ND);
        } else {
            ret = CreateAclTensor(biasData, {shapeWeight[0]}, &deviceBias, ACL_FLOAT, &bias, ACL_FORMAT_ND);
        }
        deviceBiasPtr.reset(deviceBias);
        biasTensorPtr.reset(bias);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        referenceBias = bias;
        if (matchingBias && dataType != ACL_FLOAT) {
            ret = CreateAclTensor(biasData, {shapeWeight[0]}, &deviceReferenceBias, ACL_FLOAT,
                                  &referenceBias, ACL_FORMAT_ND);
            deviceReferenceBiasPtr.reset(deviceReferenceBias);
            referenceBiasTensorPtr.reset(referenceBias);
            CHECK_RET(ret == ACL_SUCCESS, return ret);
        }
    }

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

    bool passed = true;
    bool catlassFailed = false;
    constexpr int kNumIters = 3;
    for (int iter = 0; iter < kNumIters; iter++) {
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor;
        // 调用aclnnConvolution第一段接口

        // ret = aclnnConvolutionGetWorkspaceSize(input, weight, nullptr, strides, pads, dilations, false, outPads, 1, result,
        //                                    1, &workspaceSize, &executor);
        ret = aclnnFconvGetWorkspaceSize(input, weight, bias, result, &workspaceSize, &executor);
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
        // Explicit preprocessing microbenchmark: leave output untouched and
        // report no convolution throughput or native/correctness comparison.
        const char* preprocessStage = std::getenv("FCONV_BENCH_PREPROCESS");
        if (preprocessStage != nullptr && *preprocessStage != '\0') {
            if (iter == kNumIters - 1) {
                float elapsedMs = 0.0f;
                ACL_CHECK(aclrtEventElapsedTime(&elapsedMs, startEvent, stopEvent));
                std::cout << "Fconv preprocessing stage: " << preprocessStage << "\n";
                std::cout << "Fconv preprocessing time: " << elapsedMs << " ms\n";
                ACL_CHECK(aclrtDestroyEvent(startEvent));
                ACL_CHECK(aclrtDestroyEvent(stopEvent));
                return ACL_SUCCESS;
            }
            continue;
        }
        // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
        auto size = GetShapeSize(shapeResult);
        std::vector<T> resultData(size, EncodeValue<T>(0.0f, dataType));
        ret = aclrtMemcpy(
            resultData.data(), resultData.size() * sizeof(T), deviceDataResult, size * sizeof(T),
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

            std::cout << "Fconv time: " << elapsedMs << " ms" << std::endl;
            std::cout << "Fconv TFLOP/s: " << (tflops / elapsedMs * 1e3) << " TFLOP/s" << std::endl;

            // ---- Correctness check against standard Convolution ----
            float baselineElapsedMs = 0.0f;
            ret = executeBaselineConvolution(
                input, weight, referenceBias, golden, strides, pads, dilations, outPads, shapeResult, stream, dataType,
                &baselineElapsedMs);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("executeBaselineConvolution failed. ERROR: %d\n", ret);
                           return ret);
            std::cout << "Native convolution time: " << baselineElapsedMs << " ms" << std::endl;
            std::cout << "Native convolution TFLOP/s: " << (tflops / baselineElapsedMs * 1e3) << " TFLOP/s"
                      << std::endl;
            std::cout << "Fconv speedup over native: " << (baselineElapsedMs / elapsedMs) << "x" << std::endl;

            if (runCatlass) {
                try {
                    FconvCatlass::Benchmark(shapeInput, shapeWeight, shapeResult, deviceDataA, deviceDataB,
                                           dataType, useBias, stream, tflops, elapsedMs);
                } catch (const std::exception& error) {
                    // Keep Native/Fconv results and their correctness status even
                    // when the optional backend is unavailable or fails.
                    catlassFailed = true;
                    std::cout << "CATLASS failed: " << error.what() << std::endl;
                }
            }

            // Compare result vs golden on host
            std::vector<T> goldenHost(size, EncodeValue<T>(0.0f, dataType));
            ret = aclrtMemcpy(
                goldenHost.data(), size * sizeof(T), deviceDataGolden, size * sizeof(T),
                ACL_MEMCPY_DEVICE_TO_HOST);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy golden from device to host failed. ERROR: %d\n", ret);
                           return ret);

            const float atol = dataType == ACL_FLOAT ? 1e-3f : (dataType == ACL_FLOAT16 ? 5e-2f : 2e-1f);
            const float rtol = dataType == ACL_FLOAT ? 1e-3f : (dataType == ACL_FLOAT16 ? 2e-2f : 5e-2f);
            int64_t match = 0;
            int64_t mismatch = 0;
            double maxAbsError = 0.0;
            double squaredErrorSum = 0.0;
            for (int64_t i = 0; i < size; ++i) {
                float a = DecodeValue(resultData[i], dataType);
                float b = DecodeValue(goldenHost[i], dataType);
                float diff = std::fabs(a - b);
                // Measure every output entry, including entries within tolerance.
                const double absError = std::isfinite(a) && std::isfinite(b)
                    ? std::fabs(static_cast<double>(a) - static_cast<double>(b))
                    : std::numeric_limits<double>::infinity();
                if (absError > maxAbsError) maxAbsError = absError;
                squaredErrorSum += absError * absError;
                if (!std::isfinite(a) || !std::isfinite(b) || diff > atol + rtol * std::fabs(b)) {
                    ++mismatch;
                } else {
                    ++match;
                }
            }
            const double mismatchPercent = size == 0 ? 0.0 : 100.0 * static_cast<double>(mismatch) / size;
            const double l2Error = std::sqrt(squaredErrorSum);
            if (mismatch != 0) passed = false;
            std::cout << "Correctness check " << (mismatch == 0 ? "PASSED" : "FAILED")
                      << " (" << mismatch << " mismatches (" << mismatchPercent << "%), " << match
                      << " matches, max abs error=" << maxAbsError << ", L2 error=" << l2Error << ")"
                      << std::endl;
            ret = aclrtSynchronizeStream(stream);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
        }
    }
    ACL_CHECK(aclrtDestroyEvent(startEvent));
    ACL_CHECK(aclrtDestroyEvent(stopEvent));
    if (!passed) return ACL_ERROR_INTERNAL_ERROR;
    return catlassFailed ? 500001 : ACL_SUCCESS;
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
    std::vector<int64_t> shapeInput = {1,1024,20,42,130};
    std::vector<int64_t> shapeWeight = {2048,1024,3,3,3};
    std::vector<int64_t> shapeResult = {1,2048,18,40,128};


    std::string dtypeName = "fp32";

    bool runCatlass = false;
    bool useBias = false;
    bool matchingBias = true;
    bool zeroInput = false;
    bool explicitNoBias = false;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--catlass") {
            runCatlass = true;
        } else if (argument == "--bias") {
            useBias = true;
        } else if (argument == "--bias-dtype=matching") {
            matchingBias = true;
        } else if (argument == "--bias-dtype=fp32") {
            matchingBias = false;
        } else if (argument.rfind("--preprocess-only=", 0) == 0) {
            const std::string stage = argument.substr(std::strlen("--preprocess-only="));
            if (stage != "input" && stage != "weights" && stage != "both") {
                std::cerr << "Expected --preprocess-only=input|weights|both\n";
                return 1;
            }
            if (setenv("FCONV_BENCH_PREPROCESS", stage.c_str(), 1) != 0) return 1;
        } else if (argument == "--zero-input") {
            zeroInput = true;
        } else if (argument == "--no-bias") {
            explicitNoBias = true;
        } else if (argument == "--help" || argument == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " [<N,C,D,H,W> <Cout,Cin,Kd,Kh,Kw> <N,Cout,Dout,Hout,Wout>]"
                      << " [fp32|fp16|bf16] [--bias|--no-bias] [--bias-dtype=fp32|matching] [--zero-input] [--catlass] [--preprocess-only=input|weights|both]\n"
                      << "Bias is disabled by default; --bias uses input-dtype [Cout] bias unless --bias-dtype=fp32 is supplied.\n";
            return 0;
        } else if (argument.rfind("--", 0) == 0) {
            std::cerr << "Unknown option: " << argument << "\n";
            return 1;
        } else {
            positional.push_back(argument);
        }
    }
    const char* preprocessing = std::getenv("FCONV_BENCH_PREPROCESS");
    if (runCatlass && preprocessing && *preprocessing) {
        std::cerr << "--catlass cannot be combined with preprocessing-only mode.\n";
        return 1;
    }
    if (useBias && explicitNoBias) {
        std::cerr << "Choose either --bias or --no-bias.\n";
        return 1;
    }
    try {
        if (positional.size() == 3 || positional.size() == 4) {
            shapeInput = ParseShape(positional[0]);
            shapeWeight = ParseShape(positional[1]);
            shapeResult = ParseShape(positional[2]);
            if (positional.size() == 4) dtypeName = positional[3];
        } else if (positional.size() == 1) {
            dtypeName = positional[0];
        } else if (!positional.empty()) {
            std::cerr << "Expected three shapes and optional dtype; use --help for usage.\n";
            return 1;
        }
    } catch (const std::exception& error) {
        std::cerr << "Invalid shape: " << error.what() << "\n";
        return 1;
    }

    aclDataType dataType;
    if (dtypeName == "fp32") {
        dataType = ACL_FLOAT;
    } else if (dtypeName == "fp16") {
        dataType = ACL_FLOAT16;
    } else if (dtypeName == "bf16") {
        dataType = ACL_BF16;
    } else {
        std::cerr << "Unsupported dtype '" << dtypeName << "'; expected fp32, fp16, or bf16.\n";
        return 1;
    }

    PrintShape("shapeInput ", shapeInput);
    PrintShape("shapeWeight", shapeWeight);
    PrintShape("shapeResult", shapeResult);
    std::cout << "dtype = " << dtypeName << "\n";
    std::cout << "bias = " << (useBias ? "yes" : "no") << "\n";
    if (zeroInput) std::cout << "input values = zero (bias-only check)\n";
    if (useBias) std::cout << "bias dtype = " << (matchingBias ? dtypeName : "fp32") << "\n";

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

    if (dataType == ACL_FLOAT) {
        ret = aclnnFconvTest<float>(shapeInput, shapeWeight, shapeResult, stream, dataType, useBias, matchingBias, zeroInput, runCatlass);
    } else {
        ret = aclnnFconvTest<uint16_t>(shapeInput, shapeWeight, shapeResult, stream, dataType, useBias, matchingBias, zeroInput, runCatlass);
    }
    // The test's local smart pointers must free device resources before reset.
    Finalize(deviceId, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFconvTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
