# conv3d_catlass plugin

Requires CANN and a CATLASS checkout (`CATLASS_ROOT`, or sibling `../catlass`).
From the Fconv repository root:

```bash
source conv/fconv/pytorch/setup.sh
bash conv/fconv/examples/conv3d_catlass/build.sh /path/to/catlass
export FCONV_CONV3D_CATLASS_LIBRARY="$PWD/build/conv3d_catlass-current/libconv3d_catlass.so"
./build/test_aclnn_fconv 1,32,3,3,18 16,32,3,3,3 1,16,1,1,16 bf16 --conv3d_catlass
```

Supports BF16/FP16 with bias on Atlas A2/A3; unsupported cases print a skip message.
Time includes packing, convolution and unpacking. Upstream CATLASS is unchanged.
`setup.sh` also attempts this build automatically.
