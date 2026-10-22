#pragma once

// Optional CATLASS kernel loaded only when --catlass is requested. Layout
// permutations execute on the device and are included in the event timing.
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <numeric>
#include <functional>
#include <vector>
#include "aclnnop/aclnn_permute.h"

namespace FconvCatlass {
inline void Check(int status, const char* operation)
{
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

struct Buffer {
    void* data = nullptr;
    explicit Buffer(size_t bytes) { Check(aclrtMalloc(&data, bytes ? bytes : 1, ACL_MEM_MALLOC_HUGE_FIRST), "CATLASS allocation"); }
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
        if (!data) throw std::runtime_error("CATLASS tensor creation failed");
    }
    ~Tensor() { if (data) aclDestroyTensor(data); }
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
};

struct Permutation {
    const Tensor& input;
    const Tensor& output;
    aclIntArray* order = nullptr;
    Permutation(const Tensor& in, const Tensor& out, const std::vector<int64_t>& dims) : input(in), output(out)
    {
        order = aclCreateIntArray(dims.data(), dims.size());
        if (!order) throw std::runtime_error("CATLASS permutation creation failed");
    }
    ~Permutation() { if (order) aclDestroyIntArray(order); }
    Permutation(const Permutation&) = delete;
    Permutation& operator=(const Permutation&) = delete;
};

struct PermutationCall {
    aclrtStream stream;
    aclOpExecutor* executor = nullptr;
    uint64_t size = 0;
    std::unique_ptr<Buffer> workspace;
    PermutationCall(const Permutation& op, aclrtStream stream_) : stream(stream_)
    {
        Check(aclnnPermuteGetWorkspaceSize(op.input.data, op.order, op.output.data, &size, &executor), "CATLASS permutation prepare");
        workspace = std::make_unique<Buffer>(size);
    }
    ~PermutationCall() { aclrtSynchronizeStream(stream); }
    void Run(aclrtStream stream) { Check(aclnnPermute(workspace->data, size, executor, stream), "CATLASS permutation"); }
};

struct Event {
    aclrtEvent data = nullptr;
    Event() { Check(aclrtCreateEventWithFlag(&data, ACL_EVENT_TIME_LINE), "CATLASS event creation"); }
    ~Event() { if (data) aclrtDestroyEvent(data); }
};

struct Library {
    void* handle = nullptr;
    Library()
    {
        const char* path = std::getenv("FCONV_CATLASS_LIBRARY");
        handle = dlopen(path && *path ? path : "libfconv_catlass.so", RTLD_NOW | RTLD_LOCAL);
        if (!handle) throw std::runtime_error(std::string("Load CATLASS plugin (set FCONV_CATLASS_LIBRARY): ") + dlerror());
    }
    ~Library() { if (handle) dlclose(handle); }
};

inline size_t Elements(const std::vector<int64_t>& shape)
{
    return std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>());
}

inline void Benchmark(const std::vector<int64_t>& x, const std::vector<int64_t>& w,
                      const std::vector<int64_t>& y, void* input, void* weight,
                      aclDataType dtype, bool hasBias, aclrtStream stream,
                      double workTflops, float fconvMs)
{
    if (dtype == ACL_FLOAT) {
        std::cout << "CATLASS FP32 is not available.\n";
        return;
    }
    for (const auto* shape : {&x, &w, &y}) {
        if (shape->size() != 5) throw std::runtime_error("CATLASS requires five dimensions");
        for (int64_t dimension : *shape) {
            if (dimension <= 0 || dimension > 65535) {
                std::cout << "CATLASS skipped: dimensions must be in [1, 65535].\n";
                return;
            }
        }
    }
    // This adapter uses CATLASS's exact 16-channel blocked layouts. Do not
    // silently pad and change the workload for unaligned pointwise cases.
    if (x[1] % 16 || w[0] % 16) {
        std::cout << "CATLASS skipped: Cin and Cout must be multiples of 16.\n";
        return;
    }
    const int64_t expectedD = x[2] - w[2] + 1;
    if (x[1] != w[1] || y != std::vector<int64_t>{x[0], w[0], expectedD, x[3] - w[3] + 1, x[4] - w[4] + 1}) {
        throw std::runtime_error("CATLASS requires an unpadded stride-1 convolution");
    }
    // Same fixed-tile L1 bound documented by CATLASS's 24_conv_bias example.
    const int64_t hi = std::min(x[3], 16 / y[4] + 1 + w[3]);
    const int64_t l1Bytes = w[3] * w[4] * 512 + hi * x[4] * 32 + 64;
    if (l1Bytes >= 524288) {
        std::cout << "CATLASS skipped: fixed tiling exceeds the documented L1 capacity.\n";
        return;
    }
    Library library;
    using Launch = int (*)(const int64_t*, const int64_t*, void*, void*, void*, void*, int, aclrtStream);
    auto launch = reinterpret_cast<Launch>(dlsym(library.handle, "FconvCatlassLaunch"));
    if (!launch) throw std::runtime_error("CATLASS plugin is missing FconvCatlassLaunch");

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
        Check(aclrtMemcpy(bias->data, biasBytes, hostBias, biasBytes, ACL_MEMCPY_HOST_TO_DEVICE), "CATLASS bias upload");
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
    Event start, stop;
    float elapsed = 0;
    try {
        for (int iteration = 0; iteration < 3; ++iteration) {
            PermutationCall a(packInput, stream), b(packWeight, stream), c(unpackOutput, stream);
            if (iteration == 2) Check(aclrtRecordEvent(start.data, stream), "CATLASS start event");
            a.Run(stream);
            b.Run(stream);
            Check(launch(x.data(), w.data(), packedInput.data, packedWeight.data,
                         packedOutput.data, bias ? bias->data : nullptr, static_cast<int>(dtype), stream), "CATLASS launch");
            c.Run(stream);
            if (iteration == 2) Check(aclrtRecordEvent(stop.data, stream), "CATLASS stop event");
            Check(aclrtSynchronizeStream(stream), "CATLASS synchronize");
        }
        Check(aclrtEventElapsedTime(&elapsed, start.data, stop.data), "CATLASS timing");
    } catch (...) {
        // Keep buffers and the loaded kernel alive until pending work finishes.
        aclrtSynchronizeStream(stream);
        throw;
    }
    if (!(elapsed > 0) || !std::isfinite(elapsed)) throw std::runtime_error("Invalid CATLASS event timing");
    std::cout << "CATLASS timing includes input/weight packing and output unpacking; fixed default tiling.\n"
              << "CATLASS time: " << elapsed << " ms\n"
              << "CATLASS TFLOP/s: " << workTflops / elapsed * 1e3 << " TFLOP/s\n"
              << "CATLASS / Fconv time ratio: " << elapsed / fconvMs << "x\n";
}
} // namespace FconvCatlass
