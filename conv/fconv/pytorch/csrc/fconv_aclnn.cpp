#include "fconv_aclnn.h"

#include "npu_cpp_extension.h"

namespace fconv_npu {

void run_aclnn_fconv(const at::Tensor& input, const at::Tensor& weight,
                     const c10::optional<at::Tensor>& bias, at::Tensor& output)
{
    EXEC_NPU_CMD_EXT(aclnnFconv, input, weight, bias, output);
}

} // namespace fconv_npu
