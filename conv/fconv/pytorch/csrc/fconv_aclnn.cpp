#include "fconv_aclnn.h"

#include "npu_cpp_extension.h"

namespace fconv_npu {

void run_aclnn_fconv(const at::Tensor& input, const at::Tensor& weight,
                     at::Tensor& output)
{
    EXEC_NPU_CMD_EXT(aclnnFconv, input, weight, output);
}

} // namespace fconv_npu
