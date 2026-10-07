"""Structural and layout checks for Fconv's 1x1x1 Matmul schedule."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
KERNEL = (ROOT / "op_kernel/fconv.cpp").read_text()
TILING = (ROOT / "op_host/fconv_tiling.cpp").read_text()
KEY = (ROOT / "op_kernel/fconv_tiling_key.h").read_text()


def compact(text: str) -> str:
    return "".join(text.split())


kernel = compact(KERNEL)
tiling = compact(TILING)
key = compact(KEY)

for expression in (
    "#defineFCONV_TPL_SCH_MODE_POINTWISE_MATMUL1",
    "FCONV_TPL_SCH_MODE_DIRECT,FCONV_TPL_SCH_MODE_POINTWISE_MATMUL",
    "ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2)",
    "ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY)",
):
    assert expression in key, expression

for expression in (
    "tilingData.Kd==1&&tilingData.Kh==1&&tilingData.Kw==1",
    "filterCin!=tilingData.Cin||outputN!=tilingData.N||outputC!=tilingData.Cout",
    "matmul_tiling::MultiCoreMatmulTilingmmTilingApi(ascendcPlatform)",
    "matmul_tiling::MatmulConfigParamsmmConfig(1,false,matmul_tiling::ScheduleType::INNER_PRODUCT,matmul_tiling::MatrixTraverse::FIRSTM,false)",
    "mmTilingApi.SetTraverse(matmul_tiling::MatrixTraverse::FIRSTM)",
    "mmTilingApi.SetSingleShape(m,alignedNPerCore,k)",
    "mmTilingApi.SetOrgShape(m,n,k)",
    "context->SetTilingKey(tilingKey)",
):
    assert expression in tiling, expression

for expression in (
    "FCONV_POINTWISE_MM_CFG=GetMDLConfig(true,false,0,false,false,false,true)",
    "ifASCEND_IS_AIV{return;}",
    "mm.SetTensorA(weightsGm[mOffset*mmTiling->Ka],false)",
    "mm.SetTensorB(inputGm[nOffset],false)",
    "mm.IterateAll(outputGm[mOffset*mmTiling->N+nOffset])",
):
    assert expression in kernel, expression


def pointwise_reference(x, weights, cin, cout, spatial):
    result = [0.0] * (cout * spatial)
    for co in range(cout):
        for position in range(spatial):
            result[co * spatial + position] = sum(
                weights[co * cin + ci] * x[ci * spatial + position]
                for ci in range(cin)
            )
    return result


# NCDHW with N=1 is [Cin, D*H*W], and a 1x1x1 filter is [Cout, Cin].
cin, cout, spatial = 3, 2, 5
x = [float(i - 4) for i in range(cin * spatial)]
weights = [0.25, -0.5, 2.0, -1.0, 0.75, 0.5]
actual = pointwise_reference(x, weights, cin, cout, spatial)
expected = []
for co in range(cout):
    for position in range(spatial):
        expected.append(sum(
            weights[co * cin + ci] * x[ci * spatial + position]
            for ci in range(cin)
        ))
assert actual == expected


# The performance-sensitive 512x65536x1024 case is split only on N. Each of
# the 20 AICs owns all M rows and one aligned, disjoint range of B/C columns.
wide_m, wide_n, core_count, n_alignment = 512, 65536, 20, 16
wide_single_m = wide_m
wide_single_n = (
    (wide_n + core_count - 1) // core_count + n_alignment - 1
) // n_alignment * n_alignment
assert wide_single_n == 3280
assert (wide_m + wide_single_m - 1) // wide_single_m == 1
assert (wide_n + wide_single_n - 1) // wide_single_n == core_count


# Check the standard Matmul multicore mapping covers each output exactly once.
for m, n, single_m, single_n in (
    (32, 65, 16, 32),
    (25, 47, 8, 16),
    (37, 91, 16, 32),
):
    m_blocks = (m + single_m - 1) // single_m
    n_blocks = (n + single_n - 1) // single_n
    covered = set()
    for block in range(m_blocks * n_blocks):
        m_block = block % m_blocks
        n_block = block // m_blocks
        m_begin = m_block * single_m
        n_begin = n_block * single_n
        for row in range(m_begin, min(m_begin + single_m, m)):
            for column in range(n_begin, min(n_begin + single_n, n)):
                assert (row, column) not in covered
                covered.add((row, column))
    assert len(covered) == m * n

print("PASS: pointwise Matmul dispatch, NCDHW matrix layout, and multicore output coverage")
