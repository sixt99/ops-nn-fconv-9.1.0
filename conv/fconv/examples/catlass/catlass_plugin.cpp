// Same fixed default tiles as CATLASS examples/shared_lib/.../conv_bias.cpp.
#include <acl/acl.h>
#include <cstdint>
#include <iostream>
#include <tiling/platform/platform_ascendc.h>
#include "catlass/arch/arch.hpp"
#include "catlass/conv/block/block_conv.hpp"
#include "catlass/conv/block/block_swizzle.hpp"
#include "catlass/conv/device/device_conv.hpp"
#include "catlass/conv/dispatch_policy.hpp"
#include "catlass/conv/kernel/conv3d_bias.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
namespace FconvCatlassGrid {
struct Grid {
    uint32_t n, d, c1, hw;
    CATLASS_HOST_DEVICE uint32_t Tasks() const { return n * d * c1 * hw; }
};
CATLASS_HOST_DEVICE inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
CATLASS_HOST_DEVICE inline uint32_t DivideUp(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
CATLASS_HOST_DEVICE inline uint32_t Start(uint32_t extent, uint32_t partitions, uint32_t index)
{
    return static_cast<uint32_t>(static_cast<uint64_t>(extent) * index / partitions);
}

// Prefer spatial partitioning, then channel, depth and batch. Enough logical
// work yields at least one task per launched Cube core, with bounded rounding.
CATLASS_HOST_DEVICE inline Grid Choose(uint32_t n, uint32_t d, uint32_t c1, uint32_t hw, uint32_t cores)
{
    if (!n || !d || !c1 || !hw || !cores) return {0, 0, 0, 0};
    Grid grid{1, 1, 1, Min(hw, cores)};
    grid.c1 = Min(c1, DivideUp(cores, grid.hw));
    grid.d = Min(d, DivideUp(cores, grid.hw * grid.c1));
    grid.n = Min(n, DivideUp(cores, grid.hw * grid.c1 * grid.d));
    return grid;
}
} // namespace FconvCatlassGrid


struct AllCoreSwizzle : Catlass::Conv::Block::Conv3dIdentityBlockSwizzle<3, 0> {
    CATLASS_DEVICE AllCoreSwizzle(Catlass::Conv3d6HdCoord shape, Catlass::Conv3d6HdCoord)
        : Conv3dIdentityBlockSwizzle(shape, Choose(shape)) {}

    CATLASS_DEVICE static Catlass::Conv3d6HdCoord Choose(Catlass::Conv3d6HdCoord shape)
    {
        const auto grid = FconvCatlassGrid::Choose(shape.n(), shape.d(), shape.c1(), shape.hw(), AscendC::GetBlockNum());
        return Catlass::Conv3d6HdCoord{grid.n, grid.d, grid.c1, grid.hw};
    }

    // Balanced boundaries avoid empty/underflowing tails when the partition
    // count is close to an extent (e.g. 33 spatial positions on 32 cores).
    CATLASS_DEVICE Catlass::Conv3d6HdCoord GetDimStartIdx(Catlass::Conv3d6HdCoord coordinate)
    {
        using FconvCatlassGrid::Start;
        return Catlass::Conv3d6HdCoord{Start(outShape.n(), loops.n(), coordinate.n()),
            Start(outShape.d(), loops.d(), coordinate.d()), Start(outShape.c1(), loops.c1(), coordinate.c1()),
            Start(outShape.hw(), loops.hw(), coordinate.hw())};
    }

    CATLASS_DEVICE Catlass::Conv3d6HdCoord GetActualBlockShape(
        Catlass::Conv3d6HdCoord coordinate, Catlass::Conv3d6HdCoord start)
    {
        using FconvCatlassGrid::Start;
        return Catlass::Conv3d6HdCoord{Start(outShape.n(), loops.n(), coordinate.n() + 1) - start.n(),
            Start(outShape.d(), loops.d(), coordinate.d() + 1) - start.d(),
            Start(outShape.c1(), loops.c1(), coordinate.c1() + 1) - start.c1(),
            Start(outShape.hw(), loops.hw(), coordinate.hw() + 1) - start.hw()};
    }
};

// Conv3D only uses Cube cores. Mark it explicitly instead of relying on the
// compiler to infer the core type through the generic CATLASS adapter.
template<class Kernel>
CATLASS_GLOBAL __attribute__((aic)) void Conv3dKernel(typename Kernel::Params params)
{
    Kernel operation;
    operation(params);
}

template<class Element, class Bias>
int Launch(const int64_t* x, const int64_t* w, void* input, void* weight,
           void* output, void* bias, aclrtStream stream)
{
    using namespace Catlass;
    using Policy = Conv::ConvAtlasA2Pingpong<1, 1, 2, 2, 1, true>;
    using Block = Conv::Block::BlockConv<Policy, ConvCoreShape<2, 2, 2, 2>,
        ConvFmapL1Shape<16, 1, 1>, ConvFilterL1Shape<1, 1, 16>, ConvL0Shape<16, 16, 16>,
        Gemm::GemmType<Element, layout::NDC1HWC0>,
        Gemm::GemmType<Element, layout::KDC1KHKWN1N0C0>,
        Gemm::GemmType<Element, layout::NDC1HWC0>, Gemm::GemmType<Bias, layout::VectorLayout>>;
    using Kernel = Conv::Kernel::ConvBias<Block, void, AllCoreSwizzle>;
    uint32_t fmap[] = {static_cast<uint32_t>(x[0]), static_cast<uint32_t>(x[2]),
        static_cast<uint32_t>(x[1] / 16), static_cast<uint32_t>(x[3]), static_cast<uint32_t>(x[4]), 16};
    uint32_t filter[] = {static_cast<uint32_t>(w[2]), static_cast<uint32_t>(w[3]),
        static_cast<uint32_t>(w[4]), static_cast<uint32_t>(w[0])};
    uint32_t pads[] = {0, 0, 0}, strides[] = {1, 1, 1}, dilations[] = {1, 1, 1};
    auto shape = Conv3dParams::MakeConvCoord(fmap, filter, pads, strides, dilations);
    typename Kernel::Arguments args{shape, static_cast<uint8_t*>(input), static_cast<uint8_t*>(weight),
                                    static_cast<uint8_t*>(output), static_cast<uint8_t*>(bias)};
    Conv::Device::DeviceConv<Kernel> operation;
    operation.Initialize(args);
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (!platform || platform->GetCoreNumAic() == 0) return ACL_ERROR_INTERNAL_ERROR;
    Conv3dKernel<Kernel><<<platform->GetCoreNumAic(), nullptr, stream>>>(operation.params());
    return ACL_SUCCESS;
}

extern "C" int FconvCatlassLaunchV2(const int64_t* x, const int64_t* w, void* input,
                                  void* weight, void* output, void* bias, int dtype, aclrtStream stream)
{
    if (!bias) return 1;
    if (dtype == ACL_BF16) return Launch<bfloat16_t, float>(x, w, input, weight, output, bias, stream);
    if (dtype == ACL_FLOAT16) return Launch<half, half>(x, w, input, weight, output, bias, stream);
    return ACL_ERROR_INVALID_PARAM;
}

extern "C" int FconvCatlassGetLaunchInfoV2(const int64_t* x, const int64_t* w, uint32_t* info)
{
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (!platform || !platform->GetCoreNumAic()) return ACL_ERROR_INTERNAL_ERROR;
    const uint32_t cores = platform->GetCoreNumAic();
    const auto grid = FconvCatlassGrid::Choose(x[0], x[2] - w[2] + 1, w[0] / 16,
                                              (x[3] - w[3] + 1) * (x[4] - w[4] + 1), cores);
    info[0] = cores;
    info[1] = cores;
    info[2] = grid.Tasks();
    info[3] = FconvCatlassGrid::Min(cores, grid.Tasks());
    return ACL_SUCCESS;
}
