#pragma once

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>

namespace fconv_npu {

// Execute the installed custom aclnnFconv operator through TorchNPU's public
// C++-extension ACLNN helper. The helper owns tensor conversion, workspace and
// executor lifetimes, custom OPP symbol discovery, and current-stream dispatch.
void run_aclnn_fconv(const at::Tensor& input, const at::Tensor& weight,
                     const c10::optional<at::Tensor>& bias, at::Tensor& output);

} // namespace fconv_npu
