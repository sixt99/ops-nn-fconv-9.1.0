#include "fconv_aclnn.h"

#include <acl/acl_base.h>
#include <acl/acl_rt.h>
#include <c10/util/ScopeExit.h>
#include <torch/extension.h>

#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <dlfcn.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace fconv_npu {
namespace {

struct aclOpExecutor;
struct aclTensor;

using AclCreateTensor = aclTensor* (*)(
    const int64_t*, uint64_t, aclDataType, const int64_t*, int64_t,
    aclFormat, const int64_t*, uint64_t, void*);
using AclDestroyTensor = int (*)(const aclTensor*);
using FconvGetWorkspaceSize = int (*)(
    const aclTensor*, const aclTensor*, aclTensor*, uint64_t*,
    aclOpExecutor**);
using FconvExecute = int (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
using InitHugeMem = int (*)(void*, bool);
using UninitHugeMem = void (*)(void*, bool);
using ReleaseHugeMem = void (*)(void*, bool);

template <typename Function>
void for_each_token(std::string_view text, char separator, Function function)
{
    for (size_t begin = 0; begin <= text.size();) {
        const size_t end = text.find(separator, begin);
        const auto token = text.substr(
            begin, end == std::string_view::npos ? text.size() - begin
                                                 : end - begin);
        if (!token.empty()) {
            function(token);
        }
        if (end == std::string_view::npos) {
            break;
        }
        begin = end + 1;
    }
}

class OpApiLibraries {
public:
    OpApiLibraries()
    {
        if (const char* paths = std::getenv("ASCEND_CUSTOM_OPP_PATH")) {
            for_each_token(paths, ':', [this](std::string_view path) {
                open(std::string(path) + "/op_api/lib/libcust_opapi.so");
            });
        }

        if (const char* opp = std::getenv("ASCEND_OPP_PATH")) {
            const std::string vendors = std::string(opp) + "/vendors";
            std::ifstream config(vendors + "/config.ini");
            std::string line;
            while (std::getline(config, line)) {
                constexpr std::string_view prefix = "load_priority=";
                if (line.rfind(prefix, 0) != 0) {
                    continue;
                }
                for_each_token(
                    std::string_view(line).substr(prefix.size()), ',',
                    [this, &vendors](std::string_view vendor) {
                        open(vendors + "/" + std::string(vendor) +
                             "/op_api/lib/libcust_opapi.so");
                    });
                break;
            }
        }

        // These names work when the CANN and custom OPP set_env scripts have
        // populated LD_LIBRARY_PATH.
        open("libcust_opapi.so");
        open("libopapi.so");
    }

    void* find(const char* name) const
    {
        for (void* handle : handles_) {
            if (void* address = dlsym(handle, name)) {
                return address;
            }
        }
        return dlsym(RTLD_DEFAULT, name);
    }

private:
    void open(const std::string& path)
    {
        // Handles stay open because queued calls can outlive this function.
        if (void* handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL)) {
            handles_.push_back(handle);
        }
    }

    std::vector<void*> handles_;
};

const OpApiLibraries& libraries()
{
    static const OpApiLibraries instance;
    return instance;
}

template <typename Function>
Function symbol(const char* name, bool required = true)
{
    void* address = libraries().find(name);
    TORCH_CHECK(
        address != nullptr || !required,
        "fconv: ACLNN symbol ", name,
        " was not found; source the CANN and FConv custom OPP environments");
    return reinterpret_cast<Function>(address);
}

aclTensor* to_acl_tensor(const at::Tensor& tensor, AclCreateTensor create)
{
    TORCH_CHECK(
        tensor.dim() == 5 && tensor.scalar_type() == at::kFloat &&
            tensor.is_contiguous(),
        "fconv: ACLNN tensors must be contiguous 5D float32 tensors");

    const int64_t storage_elements =
        static_cast<int64_t>(tensor.storage().nbytes() / tensor.itemsize());
    return create(
        tensor.sizes().data(), tensor.dim(), ACL_FLOAT,
        tensor.strides().data(), tensor.storage_offset(), ACL_FORMAT_NCDHW,
        &storage_elements, 1, const_cast<void*>(tensor.storage().data()));
}

struct CallState {
    CallState(const at::Tensor& input, const at::Tensor& weight,
              const at::Tensor& output, AclDestroyTensor destroy,
              ReleaseHugeMem release)
        : tensors{input, weight, output}, destroy_tensor(destroy), release(release)
    {
    }

    ~CallState()
    {
        cleanup();
    }

    void cleanup() noexcept
    {
        if (cleaned) {
            return;
        }
        cleaned = true;
        for (aclTensor* descriptor : descriptors) {
            if (descriptor != nullptr) {
                destroy_tensor(descriptor);
            }
        }
        if (release != nullptr) {
            release(nullptr, false);
        }
    }

    std::array<at::Tensor, 3> tensors;
    std::array<aclTensor*, 3> descriptors{};
    at::Tensor workspace;
    aclOpExecutor* executor = nullptr;
    AclDestroyTensor destroy_tensor;
    ReleaseHugeMem release;
    bool cleaned = false;
};

std::string acl_error()
{
    const char* error = aclGetRecentErrMsg();
    return error == nullptr ? "no ACL error detail" : error;
}

} // namespace

void run_aclnn_fconv(const at::Tensor& input, const at::Tensor& weight,
                     at::Tensor& output)
{
    static const auto create = symbol<AclCreateTensor>("aclCreateTensor");
    static const auto destroy = symbol<AclDestroyTensor>("aclDestroyTensor");
    static const auto get_workspace =
        symbol<FconvGetWorkspaceSize>("aclnnFconvGetWorkspaceSize");
    static const auto execute = symbol<FconvExecute>("aclnnFconv");
    static const auto init =
        symbol<InitHugeMem>("InitHugeMemThreadLocal", false);
    static const auto uninit =
        symbol<UninitHugeMem>("UnInitHugeMemThreadLocal", false);
    static const auto release =
        symbol<ReleaseHugeMem>("ReleaseHugeMem", false);

    if (init != nullptr) {
        const int status = init(nullptr, false);
        TORCH_CHECK(status == 0, "fconv: ACLNN initialization failed: ",
                    status, ": ", acl_error());
    }
    const auto uninit_guard = c10::make_scope_exit([] {
        if (uninit != nullptr) {
            uninit(nullptr, false);
        }
    });

    auto state =
        std::make_shared<CallState>(input, weight, output, destroy, release);
    for (size_t index = 0; index < state->tensors.size(); ++index) {
        state->descriptors[index] =
            to_acl_tensor(state->tensors[index], create);
        TORCH_CHECK(state->descriptors[index] != nullptr,
                    "fconv: aclCreateTensor returned null");
    }

    uint64_t workspace_size = 0;
    const int prepare_status = get_workspace(
        state->descriptors[0], state->descriptors[1], state->descriptors[2],
        &workspace_size, &state->executor);
    TORCH_CHECK(prepare_status == 0,
                "fconv: aclnnFconvGetWorkspaceSize failed: ", prepare_status,
                ": ", acl_error());

    void* workspace = nullptr;
    if (workspace_size != 0) {
        TORCH_CHECK(
            workspace_size <=
                static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
            "fconv: ACLNN workspace is too large: ", workspace_size);
        state->workspace = at::empty(
            {static_cast<int64_t>(workspace_size)},
            input.options().dtype(at::kByte));
        workspace = state->workspace.mutable_data_ptr();
    }

    const aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    const auto handler = [state, workspace, workspace_size, stream]() -> int {
        const int status =
            execute(workspace, workspace_size, state->executor, stream);
        const std::string detail = status == 0 ? "" : acl_error();
        state->cleanup();
        TORCH_CHECK(status == 0, "fconv: aclnnFconv failed: ", status,
                    ": ", detail);
        return status;
    };
    at_npu::native::OpCommand::RunOpApiV2("aclnnFconv", handler);
}

} // namespace fconv_npu
