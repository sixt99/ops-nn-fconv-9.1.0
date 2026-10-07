#!/usr/bin/env python3
"""Simulate Fconv's 1x1x1 multicore Matmul path on the CPU.

This models the GM pointer offsets and row-major strides used by fconv.cpp.
It intentionally does not model L1/L0 transfers or HF32 rounding.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CubeTiling:
    M: int
    N: int
    Ka: int
    Kb: int
    singleCoreM: int
    singleCoreN: int
    usedCoreNum: int


def validate_ascend_nd_limits(tiling: CubeTiling, intrinsics_check: bool) -> None:
    """Validate the documented pre-Ascend-950 ND source-row limits."""
    limit = 65535
    if not intrinsics_check and tiling.Ka > limit:
        raise ValueError(f"A row width Ka={tiling.Ka} exceeds {limit} without intrinsicsCheck")
    if not intrinsics_check and tiling.N > limit:
        raise ValueError(f"B row width N={tiling.N} exceeds {limit} without intrinsicsCheck")


def simulate_kernel(x_flat: np.ndarray, weights_flat: np.ndarray, tiling: CubeTiling) -> np.ndarray:
    """Execute the same block mapping and flat GM addressing as fconv.cpp."""
    assert tiling.Ka == tiling.Kb
    assert weights_flat.size == tiling.M * tiling.Ka
    assert x_flat.size == tiling.Kb * tiling.N

    output_flat = np.full(tiling.M * tiling.N, np.nan, dtype=np.float32)
    writes = np.zeros(tiling.M * tiling.N, dtype=np.uint8)
    m_block_count = (tiling.M + tiling.singleCoreM - 1) // tiling.singleCoreM

    for block_idx in range(tiling.usedCoreNum):
        m_block = block_idx % m_block_count
        n_block = block_idx // m_block_count
        m_offset = m_block * tiling.singleCoreM
        n_offset = n_block * tiling.singleCoreN

        # These are the unsigned expressions used in the kernel. A valid tiling
        # must not create a core whose M/N offset is outside the full matrix.
        assert m_offset < tiling.M, (block_idx, "M", m_offset, tiling.M)
        assert n_offset < tiling.N, (block_idx, "N", n_offset, tiling.N)
        current_m = min(tiling.M - m_offset, tiling.singleCoreM)
        current_n = min(tiling.N - n_offset, tiling.singleCoreN)

        # Equivalent to:
        #   SetTensorA(weightsGm[mOffset * Ka], false)
        #   SetTensorB(inputGm[nOffset], false)
        # with full row strides Ka and N supplied by SetOrgShape.
        for local_m in range(current_m):
            a_begin = (m_offset + local_m) * tiling.Ka
            a_row = weights_flat[a_begin : a_begin + tiling.Ka]
            for local_n in range(current_n):
                global_n = n_offset + local_n
                b_column = x_flat[global_n : tiling.Kb * tiling.N : tiling.N]
                c_index = (m_offset + local_m) * tiling.N + global_n
                output_flat[c_index] = np.dot(a_row, b_column)
                writes[c_index] += 1

    if not np.all(writes == 1):
        missing = int(np.count_nonzero(writes == 0))
        duplicate = int(np.count_nonzero(writes > 1))
        raise AssertionError(f"invalid core coverage: missing={missing}, duplicate={duplicate}")
    return output_flat


def run_case(name: str, cout: int, cin: int, d: int, h: int, w: int,
             single_m: int, single_n: int, seed: int) -> None:
    spatial = d * h * w
    rng = np.random.default_rng(seed)
    # Physical NCDHW and OIDHW tensors. With N=1 and a 1x1x1 filter these
    # flatten exactly to row-major [Cin, spatial] and [Cout, Cin].
    x_ncdhw = rng.uniform(-1, 1, size=(1, cin, d, h, w)).astype(np.float32)
    weights_oidhw = rng.uniform(-1, 1, size=(cout, cin, 1, 1, 1)).astype(np.float32)

    m_blocks = (cout + single_m - 1) // single_m
    n_blocks = (spatial + single_n - 1) // single_n
    tiling = CubeTiling(cout, spatial, cin, cin, single_m, single_n, m_blocks * n_blocks)
    simulated = simulate_kernel(x_ncdhw.ravel(), weights_oidhw.ravel(), tiling)

    # Optimized BLAS-backed matrix multiplication (the target operation).
    blas_reference = weights_oidhw.reshape(cout, cin) @ x_ncdhw.reshape(cin, spatial)
    # Independent 1x1x1 convolution expression in NCDHW/OIDHW coordinates.
    convolution_reference = np.einsum(
        "oc,ncdhw->nodhw", weights_oidhw[:, :, 0, 0, 0], x_ncdhw, optimize=True
    )

    simulated_matrix = simulated.reshape(cout, spatial)
    np.testing.assert_allclose(simulated_matrix, blas_reference, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(
        simulated_matrix.reshape(1, cout, d, h, w),
        convolution_reference,
        rtol=2e-5,
        atol=2e-5,
    )
    max_error = float(np.max(np.abs(simulated_matrix - convolution_reference.reshape(cout, spatial))))
    print(
        f"PASS {name:18s} shape=({cout},{cin},{d},{h},{w}) "
        f"tiles=({single_m},{single_n}) cores={tiling.usedCoreNum} max_error={max_error:.3e}"
    )


def main() -> None:
    cases = (
        ("tiny", 2, 3, 1, 2, 5, 2, 8, 1),
        ("M-tail", 25, 13, 1, 1, 47, 8, 64, 2),
        ("N-tail", 16, 9, 1, 5, 13, 16, 32, 3),
        ("M-and-N split", 37, 17, 1, 7, 13, 16, 32, 4),
        ("3D pointwise", 64, 32, 3, 5, 7, 16, 48, 5),
    )
    for case in cases:
        run_case(*case)
    print("All row-major pointwise Matmul simulations match NumPy BLAS and direct 1x1x1 convolution.")

    # The failing device shape is mathematically valid, but its B matrix has a
    # 109200-element ND row. The default MatmulConfig cannot issue that MTE2
    # transfer correctly on pre-Ascend-950 products.
    reported = CubeTiling(2048, 20 * 42 * 130, 1024, 1024, 128, 109200 // 20, 20)
    try:
        validate_ascend_nd_limits(reported, intrinsics_check=False)
    except ValueError as error:
        print(f"EXPECTED DEVICE-CONSTRAINT FAILURE: {error}")
    else:
        raise AssertionError("the old default MatmulConfig unexpectedly accepted N > 65535")
    validate_ascend_nd_limits(reported, intrinsics_check=True)
    print("PASS reported shape's ND transfer constraint with intrinsicsCheck enabled")


if __name__ == "__main__":
    main()
