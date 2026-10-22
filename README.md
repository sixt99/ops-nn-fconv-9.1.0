# Fconv

Conv3D for Ascend NPUs, built on ops-nn.

```bash
bash conv/fconv/pytorch/setup.sh
source conv/fconv/pytorch/setup.sh
./build/test_aclnn_fconv 1,32,3,3,18 16,32,3,3,3 1,16,1,1,16 bf16
```

Requirements and installation: [Python setup](conv/fconv/pytorch/README.md).

- [Standalone comparison](conv/fconv/examples/README.md)
- [conv3d_catlass plugin](conv/fconv/examples/conv3d_catlass/README.md)
- [Upstream ops-nn documentation](docs/README.md)
- [License](LICENSE)
