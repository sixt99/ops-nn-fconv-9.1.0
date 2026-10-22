#pragma once

#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <stdexcept>
#include <numeric>
#include <functional>
#include <vector>
#include "aclnnop/aclnn_permute.h"
#include <acl/acl.h>
#include <cstring>
#include <limits>

struct ConvolutionCheck {
    int64_t matches = 0, mismatches = 0;
    double mismatchPercent = 0, maxAbsError = 0, l2Error = 0;
};

inline float ReadConvolutionElement(const void* data, size_t index, aclDataType dtype)
{
    if (dtype == ACL_FLOAT) return static_cast<const float*>(data)[index];
    const uint16_t bits = static_cast<const uint16_t*>(data)[index];
    if (dtype == ACL_FLOAT16) return aclFloat16ToFloat(bits);
    const uint32_t full = static_cast<uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &full, sizeof(value));
    return value;
}

inline ConvolutionCheck CompareConvolution(const void* actual, const void* conv3d_ops_nn, size_t size, aclDataType dtype)
{
    const float atol = dtype == ACL_FLOAT ? 1e-3f : (dtype == ACL_FLOAT16 ? 5e-2f : 2e-1f);
    const float rtol = dtype == ACL_FLOAT ? 1e-3f : (dtype == ACL_FLOAT16 ? 2e-2f : 5e-2f);
    ConvolutionCheck result;
    double squaredErrorSum = 0;
    for (size_t i = 0; i < size; ++i) {
        const float a = ReadConvolutionElement(actual, i, dtype);
        const float b = ReadConvolutionElement(conv3d_ops_nn, i, dtype);
        const double error = std::isfinite(a) && std::isfinite(b)
            ? std::fabs(static_cast<double>(a) - static_cast<double>(b))
            : std::numeric_limits<double>::infinity();
        if (error > result.maxAbsError) result.maxAbsError = error;
        squaredErrorSum += error * error;
        if (!std::isfinite(a) || !std::isfinite(b) || std::fabs(a - b) > atol + rtol * std::fabs(b)) {
            ++result.mismatches;
        } else {
            ++result.matches;
        }
    }
    result.mismatchPercent = size ? 100.0 * result.mismatches / size : 0;
    result.l2Error = std::sqrt(squaredErrorSum);
    return result;
}

inline void PrintConvolutionCheck(const ConvolutionCheck& result, const char* label)
{
    std::cout << label << ' ' << (result.mismatches == 0 ? "PASSED" : "FAILED")
              << " (" << result.mismatches << " mismatches (" << result.mismatchPercent << "%), "
              << result.matches << " matches, max abs error=" << result.maxAbsError
              << ", L2 error=" << result.l2Error << ")" << std::endl;
}

// Optional conv3d_catlass kernel loaded only when --conv3d_catlass is requested. Layout
// permutations execute on the device and are included in the event timing.
namespace Conv3dCatlass {
inline void Check(int status, const char* operation)
{
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

struct Buffer {
    void* data = nullptr;
    explicit Buffer(size_t bytes) { Check(aclrtMalloc(&data, bytes ? bytes : 1, ACL_MEM_MALLOC_HUGE_FIRST), "conv3d_catlass allocation"); }
    ~Buffer() { if (data) aclrtFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Tensor {
    aclTensor* data = nullptr;
    Tensor(void* address, const std::vector<int64_t>& shape, aclDataType dtype)
    {
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size() - 1; i > 0; --i) strides[i - 1] = strides[i] * shape[i];
        data = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0,
                              ACL_FORMAT_ND, shape.data(), shape.size(), address);
        if (!data) throw std::runtime_error("conv3d_catlass tensor creation failed");
    }
    ~Tensor() { if (data) aclDestroyTensor(data); }
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
};

struct Permutation {
    const Tensor& input;
    const Tensor& output;
    aclIntArray* order = nullptr;
    aclOpExecutor* executor = nullptr;
    uint64_t size = 0;
    std::unique_ptr<Buffer> workspace;
    Permutation(const Tensor& in, const Tensor& out, const std::vector<int64_t>& dims) : input(in), output(out)
    {
        order = aclCreateIntArray(dims.data(), dims.size());
        if (!order) throw std::runtime_error("conv3d_catlass permutation creation failed");
    }
    void Prepare()
    {
        Check(aclnnPermuteGetWorkspaceSize(input.data, order, output.data, &size, &executor), "conv3d_catlass permutation prepare");
        workspace = std::make_unique<Buffer>(size);
    }
    void Run(aclrtStream stream)
    {
        Check(aclnnPermute(workspace->data, size, executor, stream), "conv3d_catlass permutation");
    }
    ~Permutation() { if (order) aclDestroyIntArray(order); }
    Permutation(const Permutation&) = delete;
    Permutation& operator=(const Permutation&) = delete;
};

struct Event {
    aclrtEvent data = nullptr;
    Event() { Check(aclrtCreateEventWithFlag(&data, ACL_EVENT_TIME_LINE), "conv3d_catlass event creation"); }
    ~Event() { if (data) aclrtDestroyEvent(data); }
};

struct Library {
    void* handle = nullptr;
    Library()
    {
        const char* path = std::getenv("FCONV_CONV3D_CATLASS_LIBRARY");
        handle = dlopen(path && *path ? path : "libconv3d_catlass.so", RTLD_NOW | RTLD_LOCAL);
        if (!handle) throw std::runtime_error(std::string("Load conv3d_catlass plugin (set FCONV_CONV3D_CATLASS_LIBRARY): ") + dlerror());
    }
    ~Library() { if (handle) dlclose(handle); }
};

inline size_t Elements(const std::vector<int64_t>& shape)
{
    return std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>());
}

inline bool Benchmark(const std::vector<int64_t>& x, const std::vector<int64_t>& w,
                      const std::vector<int64_t>& y, void* input, void* weight,
                      const void* conv3d_ops_nnReference, aclDataType dtype, bool hasBias, aclrtStream stream,
                      double workTflops, float opsNnMs)
{
    if (dtype == ACL_FLOAT) {
        std::cout << "conv3d_catlass FP32 is not available.\n";
        return true;
    }
    if (!hasBias) {
        std::cout << "conv3d_catlass skipped: convolution without bias is not supported.\n";
        return true;
    }
    for (const auto* shape : {&x, &w, &y}) {
        if (shape->size() != 5) throw std::runtime_error("conv3d_catlass requires five dimensions");
        for (int64_t dimension : *shape) {
            if (dimension <= 0 || dimension > 65535) {
                std::cout << "conv3d_catlass skipped: dimensions must be in [1, 65535].\n";
                return true;
            }
        }
    }
    // This adapter uses conv3d_catlass's exact 16-channel blocked layouts. Do not
    // silently pad and change the workload for unaligned pointwise cases.
    if (x[1] % 16 || w[0] % 16) {
        std::cout << "conv3d_catlass skipped: Cin and Cout must be multiples of 16.\n";
        return true;
    }
    const int64_t expectedD = x[2] - w[2] + 1;
    if (x[1] != w[1] || y != std::vector<int64_t>{x[0], w[0], expectedD, x[3] - w[3] + 1, x[4] - w[4] + 1}) {
        throw std::runtime_error("conv3d_catlass requires an unpadded stride-1 convolution");
    }
    // Same fixed-tile L1 bound documented by conv3d_catlass's 24_conv_bias example.
    const int64_t hi = std::min(x[3], 16 / y[4] + 1 + w[3]);
    const int64_t l1Bytes = w[3] * w[4] * 512 + hi * x[4] * 32 + 64;
    if (l1Bytes >= 524288) {
        std::cout << "conv3d_catlass skipped: fixed tiling exceeds the documented L1 capacity.\n";
        return true;
    }
    Library library;
    using Launch = int (*)(const int64_t*, const int64_t*, void*, void*, void*, void*, int, aclrtStream);
    auto launch = reinterpret_cast<Launch>(dlsym(library.handle, "Conv3dCatlassLaunchV2"));
    using Describe = int (*)(const int64_t*, const int64_t*, uint32_t*);
    auto describe = reinterpret_cast<Describe>(dlsym(library.handle, "Conv3dCatlassGetLaunchInfoV2"));
    if (!launch || !describe) throw std::runtime_error("conv3d_catlass plugin is outdated; run conv/fconv/examples/conv3d_catlass/build.sh (V2 symbols missing)");
    uint32_t info[4]{};
    Check(describe(x.data(), w.data(), info), "conv3d_catlass launch configuration");
    if (!info[0] || info[1] != info[0] || !info[2] || info[3] != std::min(info[1], info[2])) {
        throw std::runtime_error("Invalid conv3d_catlass core configuration");
    }


    const int64_t ci1 = x[1] / 16, co1 = w[0] / 16;
    Buffer packedInput(Elements(x) * 2), packedWeight(Elements(w) * 2);
    Buffer packedOutput(Elements(y) * 2), output(Elements(y) * 2);
    std::unique_ptr<Buffer> bias;
    if (hasBias) {
        const size_t biasBytes = w[0] * (dtype == ACL_BF16 ? sizeof(float) : sizeof(uint16_t));
        bias = std::make_unique<Buffer>(biasBytes);
        std::vector<float> floats(w[0]);
        std::vector<uint16_t> halves(w[0]);
        for (int64_t i = 0; i < w[0]; ++i) {
            floats[i] = (static_cast<int>(i % 17) - 8) / 8.0f;
            halves[i] = aclFloatToFloat16(floats[i]);
        }
        const void* hostBias = dtype == ACL_BF16 ? static_cast<void*>(floats.data()) : static_cast<void*>(halves.data());
        Check(aclrtMemcpy(bias->data, biasBytes, hostBias, biasBytes, ACL_MEMCPY_HOST_TO_DEVICE), "conv3d_catlass bias upload");
    }

    Tensor inputView(input, {x[0], ci1, 16, x[2], x[3], x[4]}, dtype);
    Tensor inputPacked(packedInput.data, {x[0], x[2], ci1, x[3], x[4], 16}, dtype);
    Tensor weightView(weight, {co1, 16, ci1, 16, w[2], w[3], w[4]}, dtype);
    Tensor weightPacked(packedWeight.data, {w[2], ci1, w[3], w[4], co1, 16, 16}, dtype);
    Tensor outputPacked(packedOutput.data, {y[0], y[2], co1, y[3], y[4], 16}, dtype);
    Tensor outputView(output.data, {y[0], co1, 16, y[2], y[3], y[4]}, dtype);
    Permutation packInput(inputView, inputPacked, {0, 3, 1, 4, 5, 2});
    Permutation packWeight(weightView, weightPacked, {4, 2, 5, 6, 0, 1, 3});
    Permutation unpackOutput(outputPacked, outputView, {0, 2, 5, 1, 3, 4});
    Event start, inputStop, weightStop, kernelStop, stop;
    float elapsed = 0;
    try {
        for (int iteration = 0; iteration < 3; ++iteration) {
            // 0xffff is NaN in both FP16 and BF16: missing writes must fail
            // correctness instead of accidentally reusing warm-up output.
            Check(aclrtMemset(packedOutput.data, Elements(y) * 2, 0xff, Elements(y) * 2), "conv3d_catlass output sentinel");
            packInput.Prepare();
            packWeight.Prepare();
            unpackOutput.Prepare();
            if (iteration == 2) Check(aclrtRecordEvent(start.data, stream), "conv3d_catlass start event");
            packInput.Run(stream);
            if (iteration == 2) Check(aclrtRecordEvent(inputStop.data, stream), "conv3d_catlass input-pack event");
            packWeight.Run(stream);
            if (iteration == 2) Check(aclrtRecordEvent(weightStop.data, stream), "conv3d_catlass weight-pack event");
            Check(launch(x.data(), w.data(), packedInput.data, packedWeight.data,
                         packedOutput.data, bias ? bias->data : nullptr, static_cast<int>(dtype), stream), "conv3d_catlass launch");
            if (iteration == 2) Check(aclrtRecordEvent(kernelStop.data, stream), "conv3d_catlass kernel event");
            unpackOutput.Run(stream);
            if (iteration == 2) Check(aclrtRecordEvent(stop.data, stream), "conv3d_catlass stop event");
            Check(aclrtSynchronizeStream(stream), "conv3d_catlass synchronize");
        }
        Check(aclrtEventElapsedTime(&elapsed, start.data, stop.data), "conv3d_catlass timing");
    } catch (...) {
        // Keep buffers and the loaded kernel alive until pending work finishes.
        aclrtSynchronizeStream(stream);
        throw;
    }
    if (!(elapsed > 0) || !std::isfinite(elapsed)) throw std::runtime_error("Invalid conv3d_catlass event timing");
    std::cout << "conv3d_catlass time: " << elapsed << " ms\n"
              << "conv3d_catlass TFLOP/s: " << workTflops / elapsed * 1e3 << " TFLOP/s\n"
              << "conv3d_catlass speedup over conv3d_ops_nn: " << opsNnMs / elapsed << "x\n";
    std::cout << "conv3d_catlass cores: available=" << info[0] << ", launched=" << info[1]
              << ", tasks=" << info[2] << ", cores_with_tasks=" << info[3] << std::endl;
    const aclrtEvent boundaries[] = {start.data, inputStop.data, weightStop.data, kernelStop.data, stop.data};
    const char* labels[] = {"input packing", "weight packing", "kernel", "output unpacking"};
    std::cout << "conv3d_catlass breakdown (ms): ";
    for (int stage = 0; stage < 4; ++stage) {
        float stageMs = 0;
        Check(aclrtEventElapsedTime(&stageMs, boundaries[stage], boundaries[stage + 1]), "conv3d_catlass stage timing");
        if (stageMs < 0 || !std::isfinite(stageMs)) throw std::runtime_error("Invalid conv3d_catlass stage timing");
        std::cout << (stage ? ", " : "") << labels[stage] << "=" << stageMs;
    }
    std::cout << "\n";
    const size_t count = Elements(y), bytes = count * sizeof(uint16_t);
    std::vector<uint16_t> actual(count);
    Check(aclrtMemcpy(actual.data(), bytes, output.data, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "conv3d_catlass result download");
    const auto correctness = CompareConvolution(actual.data(), conv3d_ops_nnReference, count, dtype);
    PrintConvolutionCheck(correctness, "conv3d_catlass correctness check");
    return correctness.mismatches == 0;
}
} // namespace Conv3dCatlass
