#pragma once

#include <ATen/Tensor.h>

namespace fconv_npu {

// Execute the installed custom aclnnFconv operator through TorchNPU's public
// C++-extension ACLNN helper. The helper owns tensor conversion, workspace and
// executor lifetimes, custom OPP symbol discovery, and current-stream dispatch.
void run_aclnn_fconv(const at::Tensor& input, const at::Tensor& weight,
                     at::Tensor& output);

} // namespace fconv_npu
