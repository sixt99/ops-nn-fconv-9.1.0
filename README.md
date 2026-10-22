# Fconv

Conv3D for Ascend NPUs, built on ops-nn.

```bash
bash conv/fconv/pytorch/setup.sh
source conv/fconv/pytorch/setup.sh
./build/test_aclnn_fconv 1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128 bf16
```

Requirements and installation: [Python setup](conv/fconv/pytorch/README.md).

- [Fconv correctness test](conv/fconv/examples/README.md)
- [Multi-backend benchmarks](../multimodal-profiling/README.md#convolution-benchmarks)
- [Upstream ops-nn documentation](docs/README.md)
- [License](LICENSE)
