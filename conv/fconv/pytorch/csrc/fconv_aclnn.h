#pragma once

#include <ATen/Tensor.h>

namespace fconv_npu {

// Execute the installed custom aclnnFconv operator on TorchNPU's current
// stream. The implementation intentionally depends only on the packaged
// TorchNPU stream/queue API and the public ACLNN C ABI. It does not depend on
// op-plugin's private tensor-storage implementation.
void run_aclnn_fconv(const at::Tensor& input, const at::Tensor& weight,
                     at::Tensor& output);

} // namespace fconv_npu
