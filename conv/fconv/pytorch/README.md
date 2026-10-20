# Fconv on Ascend

Requires Ascend 910B, CANN 9.1.0, PyTorch 2.10.0 and TorchNPU 2.10.0.post4.
Use the same Python environment for installation and inference.

## Install or reinstall

Stop inference first. Run with write access to CANN. These commands rebuild
Fconv's operator package and Python wheel; they do not reinstall CANN or vLLM.
Setup also builds and runs the standalone native/Fconv comparison with its
default shapes, leaving `build/test_aclnn_fconv` ready for benchmarks.
`custom_nn` must contain only Fconv. Setup deletes both previous Fconv vendors
and the troubleshooting backups, then installs only `custom_nn`. No backups.

```bash
cd /workspace/ops-nn-fconv-9.1.0
bash conv/fconv/pytorch/setup.sh
```

## Run

In each new terminal:

```bash
source /workspace/ops-nn-fconv-9.1.0/conv/fconv/pytorch/setup.sh
cd /workspace/multimodal-profiling
bash fconv/run_with_fconv.sh python3 benchmark/run_i2v.py ...
```

Replace `...` with your benchmark arguments. NPU 0 is the default;
set `ASCEND_RT_VISIBLE_DEVICES` to select another device.
The setup script clears `LD_PRELOAD`. Do not preload `libcust_opapi.so`:
it caused Python forkserver signal errors.

## Check installation

```bash
cd /workspace/ops-nn-fconv-9.1.0/conv/fconv/pytorch
python3 -m unittest discover -s tests
```

Supported Conv3d calls use Fconv; other calls use native convolution.
The final statistics show how many calls used each path.

## Standalone C++ test

From the repository root, after installation:

```bash
source conv/fconv/pytorch/setup.sh
bash build.sh --run_example fconv eager cust --vendor_name=custom
./build/test_aclnn_fconv 1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128 fp32 --bias
```

This builds and runs `build/test_aclnn_fconv`, comparing Fconv with native
convolution. See [shape and bias arguments](../examples/README.md).
