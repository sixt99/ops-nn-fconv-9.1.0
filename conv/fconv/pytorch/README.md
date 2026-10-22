# Install Fconv

Requires Ascend 910B, CANN 9.1.0, PyTorch 2.10.0 and TorchNPU 2.10.0.post4.
Build and run in the same Python environment.

From the repository root:

```bash
bash conv/fconv/pytorch/setup.sh
source conv/fconv/pytorch/setup.sh
```

Setup rebuilds and installs the operator and Python package, then builds and
runs the standalone test. It replaces previous Fconv vendor installations and
backups; `custom_nn` must be dedicated to Fconv. CANN write access is required.

Setup also attempts the [conv3d_catlass build](../examples/conv3d_catlass/README.md).
Failure to build that optional plugin does not fail Fconv installation.

Source `setup.sh` in each new terminal to load the environment without rebuilding.
See [test arguments](../examples/README.md) and the
[inference bridge](../../../../multimodal-profiling/fconv/README.md).
