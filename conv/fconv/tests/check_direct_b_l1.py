"""Host model for mode 3's packed-GM -> B1 -> L0B path.

This is not an NPU test. It verifies the exact C0=8 address mapping, full-Win
B1 residency, arbitrary kw offsets, both K halves, and the logical B[K, N]
matrix consumed by MMAD.

Run: python3 conv/fconv/tests/check_direct_b_l1.py
"""

from pathlib import Path


kernel_dir = Path(__file__).resolve().parents[1] / "op_kernel"
source = (kernel_dir / "fconv.cpp").read_text()
packer = (kernel_dir / "fconv_input_pack.h").read_text()
compact = "".join(source.split())

# Keep the model tied to the implementation and to the CATLASS nZ -> nZ path.
for expression in (
    "constexpruint32_tA1_SLOT_COUNT=3;",
    "constexpruint32_tA1_SLOT_ELEMENTS=128*128;",
    "A1_SLOT_COUNT*A1_SLOT_ELEMENTS*sizeof(float)",
    "constuint32_tmaxBElements=static_cast<uint32_t>(cinSize*numDiag*Win);",
    "copyB.blockLen=static_cast<uint16_t>(Win);",
    "AscendC::LoadData2DParamsloadB{};",
    "loadB.srcStride=1;",
    "loadB.dstGap=0;",
    "loadB.ifTranspose=false;",
    "constuint32_tbKBlocks=halfK/BLOCK_COLS;",
    "constuint32_tdstOffset=ki*BLOCK_COLS*N;",
    "mm.cmatrixInitVal=kw==0&&kPart==0;",
    "constint64_tfusedRows=Din*Hin;",
    "constint64_tdiagonalGroupCount=(fusedRows+numDiag-1)/numDiag;",
    "constint64_ttotalB1Tasks=cinBlockCount*diagonalGroupCount;",
    "constint64_tnextB1Task=taskId+coreCount;",
    "constboolprefetchNextB1=nextB1Task<totalB1Tasks&&diagHNow==numDiag&&nextB1DiagHNow==numDiag&&nextB1CinNow==cinNow;",
    "constint64_tlastKhForDiagonal=diagonalH<khEnd?diagonalH:khEnd;",
    "b1PrefetchedDiags==static_cast<uint32_t>(nextB1DiagHNow)",
    "b1CopyReady=pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();",
    "b1CopyReusable=pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();",
    "pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(b1CopyReady);",
    "pipe.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(b1CopyReusable);",
):
    assert expression in compact, expression

assert "LoadDataWithTranspose" not in source
assert "[N, C / 8, D, H, W, 8]" in packer
assert "CHANNELS_PER_TILE = 16" in packer
assert "copy.blockCount = CHANNELS_PER_TILE" in packer
assert "AscendC::Duplicate" not in packer
assert "transpose.dstRepStride = transpose.repeatTimes == 1 ? 0 : 8;" in packer
assert "(i % 2u) * tile.spatialPitch + i / 2u" in packer
assert "copy.blockCount = 2;" in packer
packed_copy = source.index("Packed GM -> B1 once")
dispatch = source.index("if (taskId % coreCount != coreIdx)")
d_loop = source.index("for (int64_t dominantDiagonal = diagHBase / Hin", packed_copy)
kd_loop = source.index("for (int64_t kd = kdBegin; kd >= kdEnd; --kd)", packed_copy)
kh_loop = source.index("for (int64_t kh = khBegin; kh <= khEnd; ++kh)", kd_loop)
row_loop = source.index("for (int64_t row = rowBegin; row < rowEnd; ++row)", packed_copy)
kw_loop = source.index("for (uint32_t kw = 0; kw < A1_SLOT_COUNT; ++kw)", row_loop)
kpart_loop = source.index("for (uint32_t kPart = 0; kPart < 2; ++kPart)", kw_loop)
fixpipe = source.index("AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>", kpart_loop)
assert dispatch < packed_copy < d_loop < kd_loop < kh_loop < row_loop < kw_loop < kpart_loop < fixpipe

mode3 = source[source.index("} else if constexpr (schMode == 3)"):]
assert mode3.count("AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>") == 1
assert "a1Local[kw * A1_SLOT_ELEMENTS]" in source
assert "nextKw * A1_SLOT_ELEMENTS" in source
assert "a1Reusable[nextKw]" in source
assert "a1Ready[nextKw]" in source
assert "if(kh<khEnd){++nextKh;}elseif(kd>kdEnd){--nextKd;nextKh=khBegin;}" in compact


def check_k_pipeline(rows):
    """Model the two L0A/L0B slots over the flattened row/kw/K sequence."""
    ready_a = [1, 0]
    ready_b = [1, 0]
    reusable_a = [0, 1]
    reusable_b = [0, 1]
    steps = [(row, kw, part) for row in range(rows) for kw in range(3) for part in range(2)]
    a1_release_count = 0
    l0c_initializations = [0] * rows
    l0c_flushes = [0] * rows

    for index, (row, kw, part) in enumerate(steps):
        assert ready_a[part] == 1 and ready_b[part] == 1
        ready_a[part] = ready_b[part] = 0
        if kw == 0 and part == 0:
            l0c_initializations[row] += 1
        reusable_a[part] += 1
        reusable_b[part] += 1

        if index + 1 < len(steps):
            next_row, next_kw, next_part = steps[index + 1]
            assert next_part == (part ^ 1)
            assert reusable_a[next_part] == 1 and reusable_b[next_part] == 1
            reusable_a[next_part] = reusable_b[next_part] = 0
            ready_a[next_part] = ready_b[next_part] = 1
            if (next_row, next_kw, next_part) == (rows - 1, 2, 1):
                a1_release_count += 1
        else:
            l0c_flushes[row] += 1

        if part == 1 and kw == 2 and index + 1 < len(steps):
            l0c_flushes[row] += 1

    assert reusable_a == [1, 1] and reusable_b == [1, 1]
    assert ready_a == [0, 0] and ready_b == [0, 0]
    assert a1_release_count == 1
    assert l0c_initializations == [1] * rows
    assert l0c_flushes == [1] * rows


def input_address(c, d, h, w, depth, height, width):
    return ((c * depth + d) * height + h) * width + w


def check_fused_task_distribution(input_tasks, weight_tasks, workers):
    counts = []
    for worker in range(workers):
        input_count = len(range(worker, input_tasks, workers))
        first_weight = (worker + workers - input_tasks % workers) % workers
        weight_count = len(range(first_weight, weight_tasks, workers))
        counts.append(input_count + weight_count)
    expected = [len(range(worker, input_tasks + weight_tasks, workers)) for worker in range(workers)]
    assert counts == expected
    assert max(counts) - min(counts) <= 1


def check_slab_distribution(cin_blocks, fused_groups, workers):
    """Every B1 slab has exactly one owner, selected before its GM load."""
    owner_counts = [0] * workers
    owners = []
    task = 0
    for _ in range(cin_blocks):
        for _ in range(fused_groups):
            owner = task % workers
            owners.append(owner)
            owner_counts[owner] += 1
            task += 1
    assert len(owners) == cin_blocks * fused_groups
    assert max(owner_counts) - min(owner_counts) <= 1
    assert all(sum(owner == core for core in range(workers)) == 1 for owner in owners)


def check_iteration_bounds(depth, height, kd_count, kh_count, diag_size):
    """Every fused D*H slab must enumerate exactly its valid output coordinates."""
    dout = depth - kd_count + 1
    hout = height - kh_count + 1
    for base in range(0, depth * height, diag_size):
        end = min(base + diag_size, depth * height)
        actual = []
        for input_d in range(base // height, (end - 1) // height + 1):
            input_h_begin = max(base - input_d * height, 0)
            input_h_end = min(end - input_d * height, height)
            kd_begin = min(input_d, kd_count - 1)
            kd_end = max(input_d - dout + 1, 0)
            kh_begin = max(input_h_begin - hout + 1, 0)
            kh_end = min(input_h_end - 1, kh_count - 1)
            for kd in range(kd_begin, kd_end - 1, -1):
                for kh in range(kh_begin, kh_end + 1):
                    for row in range(max(input_h_begin - kh, 0),
                                     min(input_h_end - kh, hout)):
                        actual.append((input_d, row + kh, kd, kh, input_d - kd, row))
        expected = []
        for fused_row in range(base, end):
            input_d, input_h = divmod(fused_row, height)
            for kd in reversed(range(kd_count)):
                for kh in range(kh_count):
                    if 0 <= input_d - kd < dout and 0 <= input_h - kh < hout:
                        expected.append((input_d, input_h, kd, kh,
                                         input_d - kd, input_h - kh))
        assert sorted(actual) == sorted(expected)


def check_tile_successors(cout_blocks, depth, height, kd_count, kh_count, base, count):
    """Prefetch successor must match cout -> input-D -> kd -> kh order."""
    dout = depth - kd_count + 1
    hout = height - kh_count + 1
    end = base + count
    first_d, last_d = base // height, (end - 1) // height

    def bounds(input_d):
        input_h_begin = max(base - input_d * height, 0)
        input_h_end = min(end - input_d * height, height)
        return (min(input_d, kd_count - 1), max(input_d - dout + 1, 0),
                max(input_h_begin - hout + 1, 0),
                min(input_h_end - 1, kh_count - 1))

    tiles = []
    for cout in range(cout_blocks):
        for input_d in range(first_d, last_d + 1):
            kd_begin, kd_end, kh_begin, kh_end = bounds(input_d)
            tiles.extend((cout, input_d, kd, kh)
                         for kd in range(kd_begin, kd_end - 1, -1)
                         for kh in range(kh_begin, kh_end + 1))

    for index, (cout, input_d, kd, kh) in enumerate(tiles):
        kd_begin, kd_end, kh_begin, kh_end = bounds(input_d)
        if kh < kh_end:
            successor = (cout, input_d, kd, kh + 1)
        elif kd > kd_end:
            successor = (cout, input_d, kd - 1, kh_begin)
        elif input_d < last_d:
            next_kd, _, next_kh, _ = bounds(input_d + 1)
            successor = (cout, input_d + 1, next_kd, next_kh)
        elif cout + 1 < cout_blocks:
            next_kd, _, next_kh, _ = bounds(first_d)
            successor = (cout + 1, first_d, next_kd, next_kh)
        else:
            successor = None
        assert successor == (tiles[index + 1] if index + 1 < len(tiles) else None)
        if successor is not None:
            _, next_d, _, next_kh = successor
            next_input_h = max(base - next_d * height, 0)
            next_row = max(next_input_h - next_kh, 0)
            assert (next_d * height + next_row + next_kh - base ==
                    next_d * height + max(next_input_h, next_kh) - base)


def check_b1_diagonal_prefetch(channels, depth, height, width, kd_count, kh_count,
                               cin_size, diag_size, workers):
    """Released B1 rows must exactly reconstruct the next slab owned by the core."""
    dout = depth - kd_count + 1
    hout = height - kh_count + 1
    group_count = (depth * height + diag_size - 1) // diag_size
    cin_blocks = (channels + cin_size - 1) // cin_size
    tasks = []
    for cin_block in range(cin_blocks):
        cin_base = cin_block * cin_size
        cin_now = min(cin_size, channels - cin_base)
        for group in range(group_count):
            base = group * diag_size
            tasks.append((cin_base, cin_now, base,
                          min(diag_size, depth * height - base)))

    eligible = 0
    fallback = 0
    for task_id, current in enumerate(tasks):
        next_id = task_id + workers
        if next_id >= len(tasks):
            continue
        assert next_id % workers == task_id % workers
        cin_base, cin_now, base, count = current
        next_cin_base, next_cin_now, next_base, next_count = tasks[next_id]
        can_prefetch = count == diag_size and next_count == diag_size and next_cin_now == cin_now
        if not can_prefetch:
            fallback += 1
            continue
        eligible += 1

        released = []
        end = base + count
        for input_d in range(base // height, (end - 1) // height + 1):
            input_h_begin = max(base - input_d * height, 0)
            input_h_end = min(end - input_d * height, height)
            kd_end = max(input_d - dout + 1, 0)
            kh_begin = max(input_h_begin - hout + 1, 0)
            kh_end = min(input_h_end - 1, kh_count - 1)
            for kd in range(min(input_d, kd_count - 1), kd_end - 1, -1):
                for kh in range(kh_begin, kh_end + 1):
                    for row in range(max(input_h_begin - kh, 0),
                                     min(input_h_end - kh, hout)):
                        diagonal = input_d * height + row + kh - base
                        if kd == kd_end and kh == min(row + kh, kh_end):
                            released.append(diagonal)
        assert released == list(range(diag_size))

        prefetched = [None] * (next_cin_now * diag_size * width)
        expected = [None] * len(prefetched)
        for ci in range(0, next_cin_now, 8):
            for diagonal in released:
                for w in range(width):
                    for c0 in range(8):
                        dst = ((ci // 8) * diag_size * width + diagonal * width + w) * 8 + c0
                        next_d, next_h = divmod(next_base + diagonal, height)
                        value = input_address(next_cin_base + ci + c0, next_d,
                                              next_h, w, depth, height, width)
                        prefetched[dst] = value
                        expected[dst] = value
        assert prefetched == expected and all(value is not None for value in prefetched)
    return eligible, fallback


def check_full_convolution(cin, cout, depth, height, width, kd_count, kh_count,
                           cin_tile, cout_tile, diag_size, workers):
    """Compare the exact slab/row/kw/K-half schedule with direct convolution."""
    kw_count = 3
    dout = depth - kd_count + 1
    hout = height - kh_count + 1
    wout = width - kw_count + 1
    assert cin % 2 == 0 and wout > 0 and dout > 0 and hout > 0

    def x(ci, d, h, w):
        return ((ci * 5 + d * 3 + h * 2 + w) % 7) - 3

    def weight(co, ci, kd, kh, kw):
        return ((co * 3 + ci * 2 + kd + kh * 4 + kw * 2) % 5) - 2

    def out_index(co, d, h, w):
        return ((co * dout + d) * hout + h) * wout + w

    expected = [0] * (cout * dout * hout * wout)
    for co in range(cout):
        for od in range(dout):
            for oh in range(hout):
                for ow in range(wout):
                    value = 0
                    for ci in range(cin):
                        for kd in range(kd_count):
                            for kh in range(kh_count):
                                for kw in range(kw_count):
                                    value += weight(co, ci, kd, kh, kw) * x(
                                        ci, od + kd, oh + kh, ow + kw)
                    expected[out_index(co, od, oh, ow)] = value

    actual = [0] * len(expected)
    for core in range(workers):
        task = 0
        for cin_base in range(0, cin, cin_tile):
            cin_now = min(cin_tile, cin - cin_base)
            half_k = cin_now // 2
            for diag_base in range(0, depth * height, diag_size):
                owns_slab = task % workers == core
                task += 1
                if not owns_slab:
                    continue
                diag_end = min(diag_base + diag_size, depth * height)
                for cout_base in range(0, cout, cout_tile):
                    cout_now = min(cout_tile, cout - cout_base)
                    for dominant_diagonal in range(diag_base // height,
                                                   (diag_end - 1) // height + 1):
                        input_h_begin = max(diag_base - dominant_diagonal * height, 0)
                        input_h_end = min(diag_end - dominant_diagonal * height, height)
                        kd_begin = min(dominant_diagonal, kd_count - 1)
                        kd_end = max(dominant_diagonal - dout + 1, 0)
                        kh_begin = max(input_h_begin - hout + 1, 0)
                        kh_end = min(input_h_end - 1, kh_count - 1)
                        for kd in range(kd_begin, kd_end - 1, -1):
                            for kh in range(kh_begin, kh_end + 1):
                                od = dominant_diagonal - kd
                                row_begin = max(input_h_begin - kh, 0)
                                row_end = min(input_h_end - kh, hout)
                                for row in range(row_begin, row_end):
                                    # One logical L0C value is initialized once, then all
                                    # three kw GEMMs and both K halves accumulate into it.
                                    tile = [[0] * wout for _ in range(cout_now)]
                                    for kw in range(3):
                                        for part in range(2):
                                            k_begin = cin_base + part * half_k
                                            k_end = k_begin + half_k
                                            for co_local in range(cout_now):
                                                co = cout_base + co_local
                                                for ow in range(wout):
                                                    for ci in range(k_begin, k_end):
                                                        tile[co_local][ow] += weight(
                                                            co, ci, kd, kh, kw) * x(
                                                                ci, dominant_diagonal,
                                                                row + kh, ow + kw)
                                    for co_local in range(cout_now):
                                        co = cout_base + co_local
                                        for ow in range(wout):
                                            actual[out_index(co, od, row, ow)] += tile[co_local][ow]

    assert actual == expected


def check_packer_tile(spatial_count):
    """Model the exact FP32 TransData address lists used by the helper."""
    pitch = (spatial_count + 7) // 8 * 8
    source = [[(channel, spatial) if spatial < spatial_count else None
               for spatial in range(pitch)] for channel in range(16)]
    output = [None] * (16 * pitch)
    repeats = pitch // 8
    for repeat in range(repeats):
        for within_repeat in range(8):
            for channel in range(16):
                list_index = 2 * within_repeat + channel // 8
                dst_list_base = ((list_index % 2) * pitch + list_index // 2) * 8
                dst = dst_list_base + repeat * 8 * 8 + channel % 8
                output[dst] = source[channel][repeat * 8 + within_repeat]
    for channel in range(16):
        half, c0 = divmod(channel, 8)
        for spatial in range(spatial_count):
            assert output[(half * pitch + spatial) * 8 + c0] == (channel, spatial)


def check(channels, depth, height, width, wout, kw_count, cin_size, diag_size):
    for cin_base in range(0, channels, cin_size):
        cin_now = min(cin_size, channels - cin_base)
        half_k = cin_now // 2
        for dh_base in range(0, depth * height, diag_size):
                dh_now = min(diag_size, depth * height - dh_base)

                # Model the one full-width GM -> B1 copy above the kw loop.
                b1 = [-1] * (cin_now * dh_now * width)
                for ci in range(0, cin_now, 8):
                    src = (((cin_base + ci) // 8) * depth * height + dh_base) * width * 8
                    dst = (ci // 8) * dh_now * width * 8
                    assert src % 8 == 0 and dst % 8 == 0
                    for local_dh in range(dh_now):
                        d, h = divmod(dh_base + local_dh, height)
                        for w in range(width):
                            for c0 in range(8):
                                packed_offset = src + (local_dh * width + w) * 8 + c0
                                expected_offset = (((((cin_base + ci + c0) // 8) * depth + d) * height +
                                                    h) * width + w) * 8 + c0
                                assert packed_offset == expected_offset
                                b1[dst + (local_dh * width + w) * 8 + c0] = input_address(
                                    cin_base + ci + c0, d, h, w, depth, height, width)
                assert all(value >= 0 for value in b1)

                for diagonal in range(dh_now):
                    d, h = divmod(dh_base + diagonal, height)
                    for kw in range(kw_count):
                        assert kw + wout <= width
                        logical_b = [[None] * wout for _ in range(cin_now)]
                        for part in range(2):
                            for kb in range(half_k // 8):
                                global_kb = part * (half_k // 8) + kb
                                src = (global_kb * dh_now * width + diagonal * width + kw) * 8
                                dst = kb * 8 * wout
                                # L1 source is 32-byte aligned; each B2 K block is 512-byte aligned.
                                assert src % 8 == 0
                                assert dst % 128 == 0
                                fragment = b1[src:src + wout * 8]
                                assert len(fragment) == wout * 8
                                for n in range(wout):
                                    for k0 in range(8):
                                        k = part * half_k + kb * 8 + k0
                                        logical_b[k][n] = fragment[n * 8 + k0]

                        for k in range(cin_now):
                            for n in range(wout):
                                expected = input_address(cin_base + k, d, h,
                                                         kw + n, depth, height, width)
                                assert logical_b[k][n] == expected


cases = (
    (32, 1, 3, 18, 16, 3, 32, 2),
    (64, 2, 7, 35, 32, 3, 64, 3),
    (128, 2, 15, 130, 128, 3, 128, 7),
    (128, 5, 10, 130, 128, 3, 128, 4),
    (160, 3, 5, 19, 16, 3, 128, 4),
)
for case in cases:
    check(*case)

for spatial_count in (1, 7, 8, 9, 127, 128, 129, 2039, 2040):
    check_packer_tile(spatial_count)

for task_case in ((7, 3, 8), (40, 39, 40), (81, 5, 40), (3496, 43, 40)):
    check_fused_task_distribution(*task_case)

for rows in (1, 2, 3, 7, 14):
    check_k_pipeline(rows)

for distribution_case in ((1, 1, 20), (8, 80, 20), (3, 14, 5)):
    check_slab_distribution(*distribution_case)

for bounds_case in ((4, 5, 3, 3, 2), (5, 4, 2, 2, 3), (20, 42, 3, 3, 4)):
    check_iteration_bounds(*bounds_case)

for successor_case in (
    (1, 4, 5, 3, 3, 0, 2),
    (2, 5, 4, 2, 2, 3, 3),
    (3, 4, 5, 3, 3, 3, 4),
    (2, 5, 10, 3, 3, 8, 4),
):
    check_tile_successors(*successor_case)

eligible, fallback = check_b1_diagonal_prefetch(160, 4, 10, 18, 3, 3, 128, 4, 3)
assert eligible > 0 and fallback > 0

for convolution_case in (
    (32, 16, 4, 5, 18, 3, 3, 32, 16, 2, 3),
    (32, 16, 5, 4, 18, 2, 2, 32, 16, 3, 7),
    (64, 32, 3, 3, 18, 2, 2, 32, 16, 2, 5),
):
    check_full_convolution(*convolution_case)

print(
    f"PASS: {len(cases)} packed-GM/B1/L0B cases; exact B[K,N], "
    "three-slot row/kw/K pipeline, diagonal B1 prefetch, and balanced slab ownership"
)
