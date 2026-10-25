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

Source `setup.sh` in each new terminal to load the environment without rebuilding.
See [test arguments](../examples/README.md) and the
[inference bridge](../../../../multimodal-profiling/fconv/README.md).

Fconv supports spatial convolutions with kernel width 3. The Python bridge routes
1×1×1 convolutions to native ops-nn; the custom operator has no pointwise path.
