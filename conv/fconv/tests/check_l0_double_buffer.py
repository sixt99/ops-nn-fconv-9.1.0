"""Check mode 3's three-kw, K-split L0 schedule with a host-side model.

This is not a device test. It verifies the actual source expressions that select
the three A1 slots and two L0A/L0B slots, then models ZZ x nZ -> NZ,
cross-kw L0C accumulation, and the event-token sequence.
Run: python3 conv/fconv/tests/check_l0_double_buffer.py
"""
from pathlib import Path


source = (Path(__file__).resolve().parents[1] / "op_kernel/fconv.cpp").read_text()
compact = "".join(source.split())

# Keep these tied to the implementation: changing the schedule must update this test.
for expression in (
    "AscendC::TEventIDa1Ready[A1_SLOT_COUNT]{};",
    "AscendC::TEventIDa1Reusable[A1_SLOT_COUNT]{};",
    "constuint32_tbSlotElements=static_cast<uint32_t>(cinSize/2*Wout);",
    "constuint16_thalfK=K/2;",
    "mm.n=N;",
    "mm.k=halfK;",
    "mm.cmatrixInitVal=kw==0&&kPart==0;",
    "a2Local[kPart*M*halfK]",
    "b2Local[kPart*bSlotElements]",
    "nextKw*A1_SLOT_ELEMENTS+nextPart*M*halfK",
    "a1Local[a1Offset+mi*BLOCK_ELEMENTS]",
    "WaitFlag<AscendC::HardEvent::M_MTE1>(aReusable[0])",
    "SetFlag<AscendC::HardEvent::MTE1_M>(aReady[0])",
    "WaitFlag<AscendC::HardEvent::MTE1_M>(aReady[kPart])",
    "SetFlag<AscendC::HardEvent::M_MTE1>(aReusable[kPart])",
    "WaitFlag<AscendC::HardEvent::MTE1_MTE2>(a1Reusable[nextKw])",
    "SetFlag<AscendC::HardEvent::MTE2_MTE1>(a1Ready[nextKw])",
    "a1Local[nextKw*A1_SLOT_ELEMENTS]",
    "int64_tprefetchedA1Task=-1;",
    "boola1TilePrefetched=taskId==prefetchedA1Task;",
    "constboolprefetchNextA1=nextB1Task<totalB1Tasks&&nextB1CinNow==cinNow;",
    "if(!hasNextATile&&prefetchNextA1)",
    "if(!currentTilePrefetched&&!a1TilePrefetched)",
    "if(hasNextATile||prefetchNextA1)",
    "nextTapBase*(Cout*Cin)+nextCoutBase*Cin+(hasNextATile?cinBase:nextB1CinBase)",
    "prefetchedA1Task=nextB1Task;",
    "constboolcurrentTilePrefetched=tilePrefetched;",
    "elseif(hasNextATile)",
    "tilePrefetched=true;",
    "AscendC::LoadData2DParamsnextLoadA=loadA;",
    "nextLoadA.srcStride=static_cast<uint16_t>(nextMBlocks);",
    "constuint32_tnextFirstDiagonal=static_cast<uint32_t>(nextDominantDiagonal*Hin+nextRowBegin+nextKh-diagHBase);",
    "constuint32_tbKBlocks=halfK/BLOCK_COLS;",
    "nextPart*bKBlocks+ki",
    "constuint32_tdstOffset=ki*BLOCK_COLS*N;",
    "loadB.ifTranspose=false;",
    "fix.nSize=N;",
):
    assert expression in compact, expression


def value_a(tile, kw, m, k):
    return (tile * 11 + kw * 5 + m * 3 + k * 7) % 13 - 6


def value_b(row, kw, k, n):
    return (row * 5 + kw * 2 + k * 3 + n * 7) % 11 - 5


def check(m_size, k_size, n_size, rows, tiles):
    half_k = k_size // 2
    a_slot = m_size * half_k
    b_slot = half_k * n_size
    c_slot = m_size * n_size
    l0a = [None] * (2 * a_slot)
    l0b = [None] * (2 * b_slot)
    l0c = [None] * (2 * c_slot)

    a_reusable = [1, 1]
    a_ready = [0, 0]
    b_reusable = [1, 1]
    b_ready = [0, 0]
    c_reusable = [1, 1]
    c_half = 0
    a1_slots = [None, None, None]
    a1_ready = [0, 0, 0]
    a1_reusable = [1, 1, 1]
    tile_prefetched = False
    cross_tile_prefetches = 0

    def load_a(tile, kw, part):
        assert a_reusable[part]
        a_reusable[part] = 0
        for m in range(m_size):
            for k in range(half_k):
                index = (part * a_slot + (m // 16) * 16 * half_k +
                         (k // 8) * 128 + (m % 16) * 8 + k % 8)
                l0a[index] = value_a(tile, kw, m, part * half_k + k)
        a_ready[part] = 1

    def load_b(part, row, kw):
        assert b_reusable[part]
        b_reusable[part] = 0
        for k in range(half_k):
            for n in range(n_size):
                index = (part * b_slot + (k // 8) * 8 * n_size +
                         (n // 16) * 128 + (n % 16) * 8 + k % 8)
                l0b[index] = value_b(row, kw, part * half_k + k, n)
        b_ready[part] = 1

    output = []
    for tile in range(tiles):
        current_tile_prefetched = tile_prefetched
        if not current_tile_prefetched:
            for kw in range(3):
                assert a1_reusable[kw]
                a1_reusable[kw] = 0
                a1_slots[kw] = tile
                a1_ready[kw] = 1
        tile_prefetched = False

        # Prime the first K half of kw=0, then alternate L0 slot 0/1 for the
        # flattened row/kw/K sequence.
        if not current_tile_prefetched:
            assert a1_ready[0] and a1_slots[0] == tile
            a1_ready[0] = 0
            load_a(tile, 0, 0)
            load_b(0, 0, 0)

        for row in range(rows):
            for kw in range(3):
                for part in range(2):
                    assert a_ready[part]
                    a_ready[part] = 0
                    assert b_ready[part]
                    b_ready[part] = 0
                    if kw == 0 and part == 0:
                        assert c_reusable[c_half]
                        c_reusable[c_half] = 0
                    for m in range(m_size):
                        for n in range(n_size):
                            total = 0
                            for k in range(half_k):
                                ai = (part * a_slot + (m // 16) * 16 * half_k +
                                      (k // 8) * 128 + (m % 16) * 8 + k % 8)
                                bi = (part * b_slot + (k // 8) * 8 * n_size +
                                      (n // 16) * 128 + (n % 16) * 8 + k % 8)
                                total += l0a[ai] * l0b[bi]
                            ci = c_half * c_slot + (n // 16) * m_size * 16 + m * 16 + n % 16
                            initialize = kw == 0 and part == 0
                            l0c[ci] = total if initialize else l0c[ci] + total
                    a_reusable[part] = 1
                    b_reusable[part] = 1

                    final_step = row + 1 == rows and kw == 2 and part == 1
                    if not final_step:
                        advance_kw = part == 1
                        advance_row = advance_kw and kw == 2
                        next_kw = 0 if advance_row else (kw + 1 if advance_kw else kw)
                        next_row = row + 1 if advance_row else row
                        next_part = part ^ 1
                        if next_row == 0 and next_part == 0:
                            assert a1_ready[next_kw] and a1_slots[next_kw] == tile
                            a1_ready[next_kw] = 0
                        load_a(tile, next_kw, next_part)
                        load_b(next_part, next_row, next_kw)
                        if next_row + 1 == rows and next_part == 1:
                            a1_reusable[next_kw] = 1
                            if tile + 1 < tiles:
                                assert a1_reusable[next_kw]
                                a1_reusable[next_kw] = 0
                                a1_slots[next_kw] = tile + 1
                                a1_ready[next_kw] = 1
                    elif tile + 1 < tiles:
                        # The final MMAD uses L0 buffer 1. Load the next tile's
                        # first A/B K half into buffer 0 at the same time.
                        assert a1_ready[0] and a1_slots[0] == tile + 1
                        a1_ready[0] = 0
                        load_a(tile + 1, 0, 0)
                        load_b(0, 0, 0)
                        tile_prefetched = True
                        cross_tile_prefetches += 1

            result = [[0] * n_size for _ in range(m_size)]
            for m in range(m_size):
                for n in range(n_size):
                    ci = c_half * c_slot + (n // 16) * m_size * 16 + m * 16 + n % 16
                    result[m][n] = l0c[ci]
                    expected = sum(
                        value_a(tile, kw, m, k) * value_b(row, kw, k, n)
                        for kw in range(3) for k in range(k_size)
                    )
                    assert result[m][n] == expected
            output.append(result)
            c_reusable[c_half] = 1
            c_half ^= 1

        if tile + 1 < tiles:
            assert a1_slots == [tile + 1] * 3 and a1_ready == [0, 1, 1]
            assert a_ready[0] and b_ready[0]
        else:
            assert a1_reusable == [1, 1, 1]

    assert a1_reusable == [1, 1, 1] and a1_ready == [0, 0, 0]
    assert a_reusable == [1, 1] and a_ready == [0, 0]
    assert b_reusable == [1, 1] and b_ready == [0, 0]
    assert c_reusable == [1, 1] and len(output) == rows * tiles
    assert cross_tile_prefetches == tiles - 1


def check_a1_task_prefetch(cin_sizes):
    """A1 crosses compatible slab boundaries without claiming that L0 was primed."""
    ready = [0, 0, 0]
    reusable = [1, 1, 1]
    prefetched_task = -1
    cold_starts = []
    cross_prefetches = []

    for task, cin_now in enumerate(cin_sizes):
        was_prefetched = task == prefetched_task
        if was_prefetched:
            prefetched_task = -1
        else:
            cold_starts.append(task)
            for kw in range(3):
                assert reusable[kw]
                reusable[kw] = 0
                ready[kw] = 1

        # The task consumes every A1 slot. Its final reads release the slots
        # at the three distinct kw/K0 points used by the kernel.
        for kw in range(3):
            assert ready[kw]
            ready[kw] = 0
            reusable[kw] = 1

        if task + 1 < len(cin_sizes) and cin_sizes[task + 1] == cin_now:
            for issue_step, kw in zip((0, 2, 4), range(3)):
                assert reusable[kw]
                reusable[kw] = 0
                ready[kw] = 1
                cross_prefetches.append((task, issue_step, kw))
            prefetched_task = task + 1

    assert cold_starts == [0] + [i for i in range(1, len(cin_sizes))
                                 if cin_sizes[i] != cin_sizes[i - 1]]
    assert all(reusable[kw] == (not ready[kw]) for kw in range(3))
    assert len(cross_prefetches) == 3 * sum(
        cin_sizes[i] == cin_sizes[i + 1] for i in range(len(cin_sizes) - 1))


schedule_cases = (
    (16, 32, 16, 1, 1),
    (16, 64, 32, 2, 2),
    (32, 96, 16, 7, 3),
    (32, 128, 32, 3, 5),
    (128, 32, 16, 2, 2),
)
for case in schedule_cases:
    check(*case)
check_a1_task_prefetch((128, 128, 128, 64, 64, 128))
cases = len(schedule_cases)

print(
    f"PASS: {cases} three-kw K-split L0 schedules; exact multi-tile GEMM "
    "results, cross-slab A1 prefetch, slot bounds, and balanced events"
)
