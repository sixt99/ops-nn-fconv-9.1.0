# Fconv on Ascend

Requires Ascend 910B, CANN 9.1.0, PyTorch 2.10.0 and TorchNPU 2.10.0.post4.
Use the same Python environment for installation and inference.

## Install or reinstall

Stop inference first. Run with write access to CANN. These commands rebuild
Fconv's operator package and Python wheel; they do not reinstall CANN or vLLM.
`custom_nn` must contain only Fconv: both old Fconv vendors are moved to
`$CANN_ROOT/disabled-vendors/` before installation.

```bash
cd /workspace/ops-nn-fconv-9.1.0
bash conv/fconv/pytorch/reinstall.sh
```

## Run

In each new terminal:

```bash
source /workspace/ops-nn-fconv-9.1.0/conv/fconv/pytorch/env.sh
cd /workspace/multimodal-profiling
ASCEND_RT_VISIBLE_DEVICES=5 bash fconv/run_with_fconv.sh python3 benchmark/run_i2v.py ...
```

Replace `5` with a free NPU and `...` with your benchmark arguments.
The environment script clears `LD_PRELOAD`. Do not preload `libcust_opapi.so`:
it caused Python forkserver signal errors.

## Check installation

```bash
cd /workspace/ops-nn-fconv-9.1.0/conv/fconv/pytorch
ASCEND_RT_VISIBLE_DEVICES=5 python3 -m unittest discover -s tests
```

Supported Conv3d calls use Fconv; other calls use native convolution.
The final statistics show how many calls used each path.
