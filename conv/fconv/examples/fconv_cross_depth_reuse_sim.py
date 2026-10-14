import math

import numpy as np


def get_info(inputs, weights, output):
    N, Cin, Din, Hin, Win = inputs
    Cout, Cin_w, Kd, Kh, Kw = weights
    N_out, Cout_out, Dout, Hout, Wout = output
    assert Cin == Cin_w
    assert N == N_out
    assert Cout == Cout_out
    assert Wout == Win - Kw + 1
    assert Hout == Hin - Kh + 1
    assert Dout == Din - Kd + 1
    gemmM = Cout
    gemmN = N * Dout * Hout * Wout
    gemmK = Cin * Kd * Kh * Kw
    return (gemmM, gemmN, gemmK), (
        N, Cin, Din, Hin, Win, Cout, Kd, Kh, Kw, Dout, Hout, Wout
    )


verbose = True

# The real kernel moves output-width fragments in groups of 16 elements.
# Keep this at 16 for hardware-valid simulations. You may set it to 4 or 2
# only to visualize the same scheduling logic with smaller tensors.
WIDTH_BLOCK_SIZE = 16

# Large hardware example:
# inputs = 1,128,43,130,130
# weights = 256,128,3,3,3
# output = 1,256,41,128,128

# Small hardware-layout-valid example: Wout is a multiple of WIDTH_BLOCK_SIZE.
inputs = 1, 2, 5, 10, 18
weights = 4, 2, 3, 3, 3
output = 1, 4, 3, 8, 16

(gemmM, gemmN, gemmK), (
    N, Cin, Din, Hin, Win, Cout, Kd, Kh, Kw, Dout, Hout, Wout
) = get_info(inputs, weights, output)

assert N == 1
assert (Kd, Kh, Kw) == (3, 3, 3)
assert WIDTH_BLOCK_SIZE > 0
assert Wout >= WIDTH_BLOCK_SIZE and Wout % WIDTH_BLOCK_SIZE == 0

# Contiguous FP32 elements. Using int32 here can overflow inside the NumPy
# ground-truth einsum for larger shapes, while the simulated L0C uses FP32.
input_tensor = np.arange(math.prod(inputs), dtype=np.float32).reshape(inputs)
weights_tensor = np.arange(math.prod(weights), dtype=np.float32).reshape(gemmM, gemmK)

# Random elements
# input_tensor = np.random.randn(math.prod(inputs)).reshape(inputs)
# weights_tensor = np.random.randn(math.prod(weights)).reshape(gemmM, gemmK)

output_tensor = np.zeros((gemmM, gemmN), dtype=np.float32)

weights_5d = weights_tensor.reshape(Cout, Cin, Kd, Kh, Kw)
windows = np.lib.stride_tricks.sliding_window_view(
    input_tensor, (Kd, Kh, Kw), axis=(2, 3, 4)
)
ground_truth = np.einsum(
    "ncdhwijk,ocijk->nodhw", windows, weights_5d, optimize=True
)

# Fconv simulator
GM_SIZE_KB = 64 * 1024 * 1024
UB_SIZE_KB = 192
L1_SIZE_KB = 512
L0A_SIZE_KB = 64
L0B_SIZE_KB = 64
L0C_SIZE_KB = 128
SIZEOF_FLOAT32 = 4

L1_buf = np.empty(L1_SIZE_KB * 1024 // SIZEOF_FLOAT32, dtype=np.float32)
L0A_buf = np.empty(L0A_SIZE_KB * 1024 // SIZEOF_FLOAT32, dtype=np.float32)
L0B_buf = np.empty(L0B_SIZE_KB * 1024 // SIZEOF_FLOAT32, dtype=np.float32)
L0C_buf = np.empty(L0C_SIZE_KB * 1024 // SIZEOF_FLOAT32, dtype=np.float32)

# The current kernel keeps three 128x128 FP32 weight matrices in A1, one for
# each kw. B1 uses the rest of L1 and stores complete Win-wide input rows.
A1_RESERVED_KB = 3 * 128 * 128 * SIZEOF_FLOAT32 // 1024
B1_RESERVED_KB = L1_SIZE_KB - A1_RESERVED_KB

# One hardware L0B/L0C tile contains at most 128 output positions.
L0_N_SIZE = 128
assert L0_N_SIZE % WIDTH_BLOCK_SIZE == 0

# gemmM in L0A x L0B
coutSize = min(128, Cout)

# gemmK in L0A x L0B
cinSize = min(128, Cin)

# B1 contains complete input rows, so this calculation uses Win, not Wout.
numDiag = int(B1_RESERVED_KB / (cinSize * Win * SIZEOF_FLOAT32 / 1024))
numDiag = max(1, numDiag)

# Keep this override only to make the small example use several B1 slabs.
numDiag = 4

coutBlockLimit = (Cout + coutSize - 1) // coutSize
cinBlockLimit = (Cin + cinSize - 1) // cinSize

# View D and H as one contiguous input-row dimension. No data is copied here.
input_tensor_dh = input_tensor.reshape(N, Cin, Din * Hin, Win)
fusedRows = Din * Hin
diagonalGroupLimit = (fusedRows + numDiag - 1) // numDiag


def get_sections(dhBase, dhEnd, kd, kh):
    sections = []
    dominantDiagonalBegin = dhBase // Hin
    dominantDiagonalEnd = (dhEnd - 1) // Hin

    for dominantDiagonal in range(
        dominantDiagonalBegin, dominantDiagonalEnd + 1
    ):
        depth = dominantDiagonal - kd
        if not 0 <= depth < Dout:
            continue

        inputRowBegin = max(dhBase - dominantDiagonal * Hin, 0)
        inputRowEnd = min(dhEnd - dominantDiagonal * Hin, Hin)
        rowBegin = max(inputRowBegin - kh, 0)
        rowEnd = min(inputRowEnd - kh, Hout)

        if rowBegin < rowEnd:
            sections.append((dominantDiagonal, depth, rowBegin, rowEnd))

    return sections


for cinBlock in range(cinBlockLimit):
    cinBase = cinBlock * cinSize
    cinNow = min(cinSize, Cin - cinBase)
    prefetchedDiagonalGroup = -1
    B1 = None

    print(f"Diagonals to cover after D*H fusion: {fusedRows}")
    print(f"Maximum fused rows in a single L1 chunk: {numDiag}")

    for diagonalGroup in range(diagonalGroupLimit):
        dhBase = diagonalGroup * numDiag
        dhEnd = min(dhBase + numDiag, fusedRows)
        dhNow = dhEnd - dhBase

        nextDhBase = dhEnd
        nextDhEnd = min(nextDhBase + numDiag, fusedRows)
        nextDhNow = nextDhEnd - nextDhBase
        prefetchNextB1 = (
            diagonalGroup + 1 < diagonalGroupLimit
            and dhNow == numDiag
            and nextDhNow == numDiag
        )

        #######################################################################
        # OPTIMIZATION 1: GM -> B1 only once for the complete input width.
        #
        # The old simulator loaded kw:Wout+kw three separate times. The current
        # kernel instead stores complete Win-wide rows in B1, and applies kw as
        # an offset during each B1 -> L0B transfer.
        if prefetchedDiagonalGroup == diagonalGroup:
            prefetchedDiagonalGroup = -1
        else:
            input_subtensor = input_tensor_dh[
                0,
                cinBase:cinBase + cinNow,
                dhBase:dhEnd,
                :,
            ]
            L1_buf[0:input_subtensor.size] = input_subtensor.flatten()
            B1 = L1_buf[0:input_subtensor.size].reshape(input_subtensor.shape)

            if verbose:
                print(
                    f"Load {input_subtensor.size * SIZEOF_FLOAT32 / 1024} KB "
                    "from GM into L1 (matB data)"
                )
        #######################################################################

        # Count the remaining B1 -> L0B reads of every physical B1 row.
        # This lets the simulator replace a row exactly after its final use,
        # even with the new kd/kh-first traversal.
        remainingB1Uses = np.zeros(dhNow, dtype=np.int64)
        for kd in range(Kd):
            for kh in range(Kh):
                sections = get_sections(dhBase, dhEnd, kd, kh)
                for dominantDiagonal, depth, rowBegin, rowEnd in sections:
                    spatialBegin = rowBegin * Wout
                    spatialEnd = rowEnd * Wout
                    outputTileCount = (
                        spatialEnd - spatialBegin + L0_N_SIZE - 1
                    ) // L0_N_SIZE

                    for outputTile in range(outputTileCount):
                        tileBegin = spatialBegin + outputTile * L0_N_SIZE
                        tileEnd = min(tileBegin + L0_N_SIZE, spatialEnd)
                        cursor = tileBegin

                        while cursor < tileEnd:
                            outputRow, widthOffset = divmod(cursor, Wout)
                            fragmentEnd = min(tileEnd, (outputRow + 1) * Wout)
                            localDh = (
                                dominantDiagonal * Hin
                                + outputRow
                                + kh
                                - dhBase
                            )
                            remainingB1Uses[localDh] += Kw * coutBlockLimit
                            cursor = fragmentEnd

        prefetchedRows = 0

        for coutBlock in range(coutBlockLimit):
            coutBase = coutBlock * coutSize
            coutNow = min(coutSize, Cout - coutBase)

            ###################################################################
            # OPTIMIZATION 2: make kd/kh outer to the input-depth sections.
            #
            # If this B1 slab crosses a D boundary, every section using the
            # same kd/kh now runs while the same three kw A1 matrices remain
            # resident. This is the proposed 24... -> 42... ordering.
            for kd in range(Kd):
                for kh in range(Kh):
                    sections = get_sections(dhBase, dhEnd, kd, kh)

                    # This weight tap has no contribution from this B1 slab.
                    if not sections:
                        continue

                    ###########################################################
                    # GM -> A1. Keep all three kw matrices resident while all
                    # applicable D sections below are processed.
                    A1 = []
                    for kw in range(Kw):
                        weights_subtensor = weights_tensor[
                            coutBase:coutBase + coutNow,
                            (cinBase + np.arange(cinNow)) * (Kd * Kh * Kw)
                            + (Kh * Kw) * kd + Kw * kh + kw,
                        ]
                        A1.append(weights_subtensor)
                    ###########################################################

                    gemm_counter = 0

                    for dominantDiagonal, depth, rowBegin, rowEnd in sections:
                        # Flatten Hout x Wout inside one output depth. A tile can
                        # cross H rows, but it never crosses a D boundary.
                        spatialBegin = rowBegin * Wout
                        spatialEnd = rowEnd * Wout
                        outputTileCount = (
                            spatialEnd - spatialBegin + L0_N_SIZE - 1
                        ) // L0_N_SIZE

                        for outputTile in range(outputTileCount):
                            tileBegin = spatialBegin + outputTile * L0_N_SIZE
                            tileEnd = min(tileBegin + L0_N_SIZE, spatialEnd)
                            tileN = tileEnd - tileBegin

                            L0C = np.zeros((coutNow, tileN), dtype=np.float32)

                            for kw in range(Kw):
                                ###################################################
                                # B1 -> L0B. Split a flattened tile at every H-row
                                # boundary because B1 rows have pitch Win, while
                                # output rows have width Wout.
                                fragments = []
                                fragmentRows = []
                                cursor = tileBegin

                                while cursor < tileEnd:
                                    outputRow, widthOffset = divmod(cursor, Wout)
                                    fragmentEnd = min(
                                        tileEnd, (outputRow + 1) * Wout
                                    )
                                    fragmentWidth = fragmentEnd - cursor

                                    localDh = (
                                        dominantDiagonal * Hin
                                        + outputRow
                                        + kh
                                        - dhBase
                                    )

                                    fragments.append(
                                        B1[
                                            :,
                                            localDh,
                                            widthOffset + kw:
                                            widthOffset + kw + fragmentWidth,
                                        ]
                                    )
                                    fragmentRows.append(localDh)
                                    cursor = fragmentEnd

                                L0B = np.concatenate(fragments, axis=1)
                                ###################################################

                                if verbose:
                                    print(L0B[0])

                                L0C += A1[kw] @ L0B
                                gemm_counter += 1

                                # The L0B copy above owns its data now. If this
                                # was a B1 row's final read, immediately replace
                                # that row with the corresponding next-slab row.
                                for localDh in fragmentRows:
                                    remainingB1Uses[localDh] -= 1
                                    assert remainingB1Uses[localDh] >= 0

                                    if (
                                        prefetchNextB1
                                        and remainingB1Uses[localDh] == 0
                                    ):
                                        B1[:, localDh, :] = input_tensor_dh[
                                            0,
                                            cinBase:cinBase + cinNow,
                                            nextDhBase + localDh,
                                            :,
                                        ]
                                        prefetchedRows += 1

                                        if verbose:
                                            print(
                                                f"Load "
                                                f"{cinNow * Win * SIZEOF_FLOAT32 / 1024} KB "
                                                "from GM into L1 (matB data)"
                                            )

                            c = depth * Hout * Wout + tileBegin
                            output_tensor[
                                coutBase:coutBase + coutNow,
                                c:c + tileN,
                            ] += L0C

                    if gemm_counter > 0 and verbose:
                        m, k = A1[0].shape
                        k2, n = L0B.shape
                        print(
                            f"    - Executed {gemm_counter} GEMMs "
                            f"(A={m}x{k}, B={k2}x{n}) reusing matrix A"
                        )
            ###################################################################

        assert np.all(remainingB1Uses == 0)
        if prefetchNextB1:
            assert prefetchedRows == nextDhNow
            prefetchedDiagonalGroup = diagonalGroup + 1


def to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


gt = to_numpy(ground_truth)
out = to_numpy(output_tensor).reshape(output)
print("Old separate-D tile count:", Din * ((Hin + numDiag - 1) // numDiag))
print("New fused-DH tile count:", diagonalGroupLimit)
print("Final fused-DH tail:", fusedRows % numDiag)
print("L2 of error is:", np.sqrt(np.sum((gt.flatten() - out.flatten()) ** 2)))
print("L0 of error is:", np.max(np.abs(gt.flatten() - out.flatten())))
np.testing.assert_allclose(out, gt, rtol=2e-4, atol=5e-4)
print("PASS")
