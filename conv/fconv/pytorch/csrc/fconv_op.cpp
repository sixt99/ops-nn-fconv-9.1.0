#include <torch/extension.h>
#include <torch/library.h>

#include "fconv_aclnn.h"

namespace fconv_npu {
namespace {

std::vector<int64_t> output_sizes(const at::Tensor& input, const at::Tensor& weight)
{
    TORCH_CHECK(input.dim() == 5, "fconv: input must be a 5D NCDHW tensor");
    TORCH_CHECK(weight.dim() == 5, "fconv: weight must be a 5D OIDHW tensor");
    TORCH_CHECK(input.size(1) == weight.size(1),
                "fconv: input channels must match weight input channels");

    const int64_t out_d = input.size(2) - weight.size(2) + 1;
    const int64_t out_h = input.size(3) - weight.size(3) + 1;
    const int64_t out_w = input.size(4) - weight.size(4) + 1;
    TORCH_CHECK(out_d > 0 && out_h > 0 && out_w > 0,
                "fconv: kernel must fit inside the input");
    return {input.size(0), weight.size(0), out_d, out_h, out_w};
}

void check_supported(const at::Tensor& input, const at::Tensor& weight,
                     const std::vector<int64_t>& sizes)
{
    TORCH_CHECK(input.device() == weight.device(),
                "fconv: input and weight must be on the same device");
    TORCH_CHECK(input.scalar_type() == weight.scalar_type() &&
                    (input.scalar_type() == at::kFloat || input.scalar_type() == at::kHalf ||
                     input.scalar_type() == at::kBFloat16),
                "fconv: input and weight must share float32, float16, or bfloat16 dtype");
    TORCH_CHECK(input.size(0) == 1, "fconv: the current kernel requires batch size N=1");

    const bool pointwise =
        weight.size(2) == 1 && weight.size(3) == 1 && weight.size(4) == 1;
    if (!pointwise) {
        TORCH_CHECK(weight.size(4) == 3,
                    "fconv: the direct path requires kernel width Kw=3");
        TORCH_CHECK(input.size(1) % 32 == 0,
                    "fconv: the direct path requires Cin to be a multiple of 32");
        TORCH_CHECK(weight.size(0) % 16 == 0,
                    "fconv: the direct path requires Cout to be a multiple of 16");
        TORCH_CHECK(sizes[4] >= 16 && sizes[4] % 16 == 0,
                    "fconv: the direct path requires Wout >= 16 and divisible by 16");
        TORCH_CHECK(input.size(4) <= 65535,
                    "fconv: the direct path requires Win <= 65535");
    }
}

void check_bias(const at::Tensor& input, const at::Tensor& weight,
                const c10::optional<at::Tensor>& bias)
{
    if (bias.has_value()) {
        TORCH_CHECK(bias->device() == input.device() && (bias->scalar_type() == at::kFloat ||
                    bias->scalar_type() == input.scalar_type()) &&
                    bias->dim() == 1 && bias->numel() == weight.size(0) && bias->is_contiguous(),
                    "fconv: bias must be a contiguous vector of length Cout on the input device, with float32 or input dtype");
    }
}

} // namespace

at::Tensor fconv_impl_npu(const at::Tensor& input, const at::Tensor& weight,
                          const c10::optional<at::Tensor>& bias)
{
    const c10::OptionalDeviceGuard device_guard(device_of(input));
    const auto sizes = output_sizes(input, weight);
    check_supported(input, weight, sizes);

    const at::Tensor contiguous_input = input.contiguous();
    const at::Tensor contiguous_weight = weight.contiguous();
    at::Tensor result = at::empty(sizes, input.options());

    check_bias(input, weight, bias);
    run_aclnn_fconv(contiguous_input, contiguous_weight, bias, result);
    return result;
}

at::Tensor fconv_impl_meta(const at::Tensor& input, const at::Tensor& weight,
                           const c10::optional<at::Tensor>& bias)
{
    check_bias(input, weight, bias);
    return at::empty(output_sizes(input, weight), input.options());
}

} // namespace fconv_npu

TORCH_LIBRARY(fconv_npu, m)
{
    m.def("fconv(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(fconv_npu, PrivateUse1, m)
{
    m.impl("fconv", TORCH_FN(fconv_npu::fconv_impl_npu));
}

TORCH_LIBRARY_IMPL(fconv_npu, Meta, m)
{
    m.impl("fconv", TORCH_FN(fconv_npu::fconv_impl_meta));
}
