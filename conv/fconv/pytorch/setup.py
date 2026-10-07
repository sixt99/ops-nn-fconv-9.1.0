import os

import torch_npu
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension
from torch_npu.utils.cpp_extension import NpuExtension


BASE_DIR = os.path.dirname(os.path.realpath(__file__))
PYTORCH_NPU_INSTALL_PATH = os.path.dirname(os.path.abspath(torch_npu.__file__))
USE_NINJA = os.getenv("USE_NINJA") == "1"

extension = NpuExtension(
    name="fconv_npu._C",
    sources=[
        os.path.join(BASE_DIR, "csrc", "fconv_op.cpp"),
        os.path.join(BASE_DIR, "csrc", "fconv_aclnn.cpp"),
    ],
    extra_compile_args=[
        "-O2",
        "-std=c++17",
        "-I" + os.path.join(PYTORCH_NPU_INSTALL_PATH, "include/third_party/acl/inc"),
    ],
    extra_link_args=["-ldl"],
)


setup(
    name="fconv-npu",
    version="0.2.1",
    description="TorchNPU adapter and inference patch for aclnnFconv",
    packages=find_packages(),
    ext_modules=[extension],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=USE_NINJA)},
    python_requires=">=3.9",
)
