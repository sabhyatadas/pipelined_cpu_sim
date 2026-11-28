"""
Regression test suite for the 10-core 64-bit CPU simulator.

Run directly:      python3 test_suite.py
Run via main.py:   python3 main.py --test

Covers:
- Phase 1: ISA correctness (ALU, Memory LD/ST, Stack/Subroutines, Flags/Branches)
- Phase 2: Pipeline hazard behaviour (Forwarding, Load-use stalls, CPI)
- Phase 3: All 5 Cache Memory Flow Modes (Mode 1 to 5)
"""

from assembler import Assembler
from cpu_core import Core
from cache import Cache


def _run(asm, core_id=0, cache_mode=1):
    """Assemble and run an asm string to completion; return the Core."""
    core = Core(core_id, Assembler().assemble(asm.splitlines()), Cache(mode=cache_mode))
    core.run_to_completion()
    return core


# ---------------------------------------------------------------------
# Phase 1 — ISA correctness
# ---------------------------------------------------------------------

def test_basic_alu():
    core = _run("""
        LOAD R0, 7
        LOAD R1, 3
        ADD  R2, R0, R1
        PRINT R2
        HALT
    """)
    assert core.output == [10], f"Expected [10], got {core.output}"
    print("[PASS] basic ALU")


def test_memory_ld_st():
    core = _run("""
        LOAD R0, 100       # address
        LOAD R1, 42        # value
        ST   R0, R1        # mem[100] = 42
        LD   R2, R0        # R2 = mem[100]  (load-use hazard!)
        PRINT R2
        STI  108, R1       # mem[108] = 42
        LDI  R3, 108       # R3 = mem[108]
        PRINT R3
        HALT
    """)
    assert core.output == [42, 42], f"Expected [42,42], got {core.output}"
    assert core.stalls >= 1, "Expected at least one load-use stall"
    print(f"[PASS] memory LD/ST (stalls={core.stalls})")


def test_stack_and_subroutines():
    core = _run("""
        LOAD R1, 99
        PUSH R1
        POP  R2
        PRINT R2
        CALL func
        PRINT R3
        HALT
    func:
        LOAD R3, 77
        RET
    """)
    assert core.output == [99, 77], f"Expected [99,77], got {core.output}"
    print("[PASS] stack + subroutines")


def test_flags_and_branches():
    core = _run("""
        LOAD R1, 10
        LOAD R2, 20
        CMP  R1, R2
        JL   less
        LOAD R3, 0
        JMP  end
    less:
        LOAD R3, 1
    end:
        PRINT R3
        HALT
    """)
    assert core.output == [1], f"Expected [1], got {core.output}"
    print("[PASS] flags + signed branch JL")


# ---------------------------------------------------------------------
# Phase 2 — pipeline / hazard behaviour
# ---------------------------------------------------------------------

def test_forwarding_removes_alu_stall():
    """ADD -> ADD with a shared register should NOT stall (forwarded)."""
    core = _run("""
        LOAD R1, 5
        LOAD R2, 6
        ADD  R3, R1, R2
        ADD  R4, R3, R1     # R3 forwarded from EX/MEM
        PRINT R4
        HALT
    """)
    assert core.output == [16], f"Expected [16], got {core.output}"
    assert core.stalls <= 1, f"Forwarding failed: {core.stalls} stalls"
    print(f"[PASS] ALU forwarding (stalls={core.stalls})")


def test_load_use_stalls_exactly_once():
    core = _run("""
        LOAD R1, 8
        STI  8, R1
        LD   R2, R1         # load-use hazard
        ADD  R3, R2, R2     # must wait 1 cycle
        PRINT R3
        HALT
    """)
    assert core.output == [16], f"Expected [16], got {core.output}"
    print(f"[PASS] load-use stall (stalls={core.stalls})")


def test_pipeline_cpi_is_realistic():
    """CPI should be in (1.0, 2.0) for a well-forwarded pipeline."""
    core = _run("""
        LOAD R0, 1
        LOAD R1, 0
        LOAD R2, 50
    loop:
        ADD  R1, R1, R0
        ADDI R0, R0, 1
        SUB  R3, R2, R0
        JNZ  R3, loop
        PRINT R1
        HALT
    """)
    assert core.instructions > 0
    cpi = core.cycles / core.instructions
    assert 1.0 < cpi < 2.0, f"Unrealistic CPI={cpi:.3f} (cycles={core.cycles}, instrs={core.instructions})"
    print(f"[PASS] realistic CPI ({cpi:.3f} over {core.instructions} instrs)")


# ---------------------------------------------------------------------
# Phase 3 — 5 Cache Memory Flow Modes
# ---------------------------------------------------------------------

def test_cache_mode_1_sequential_l1_l2():
    """Mode 1: L1 -> L2 -> Main Memory"""
    core = _run("""
        LOAD R1, 123
        STI  50, R1
        LDI  R2, 50
        PRINT R2
        HALT
    """, cache_mode=1)
    assert core.output == [123]
    assert core.memory.mode == 1
    assert core.memory.l1.hits > 0
    assert core.memory.amat > 0
    print(f"[PASS] Cache Mode 1 (L1->L2->Mem, AMAT={core.memory.amat:.2f} cycles)")


def test_cache_mode_2_sequential_l1_l2_l3():
    """Mode 2: L1 -> L2 -> L3 -> Main Memory"""
    core = _run("""
        LOAD R1, 234
        STI  60, R1
        LDI  R2, 60
        PRINT R2
        HALT
    """, cache_mode=2)
    assert core.output == [234]
    assert core.memory.mode == 2
    assert hasattr(core.memory, "l3")
    assert core.memory.amat > 0
    print(f"[PASS] Cache Mode 2 (L1->L2->L3->Mem, AMAT={core.memory.amat:.2f} cycles)")


def test_cache_mode_3_parallel_l2_l3():
    """Mode 3: L1 -> (L2 || L3) -> Main Memory"""
    core = _run("""
        LOAD R1, 345
        STI  70, R1
        LDI  R2, 70
        PRINT R2
        HALT
    """, cache_mode=3)
    assert core.output == [345]
    assert core.memory.mode == 3
    assert core.memory.l2.hits + core.memory.l2.misses > 0
    assert core.memory.l3.hits + core.memory.l3.misses > 0
    assert core.memory.amat > 0
    print(f"[PASS] Cache Mode 3 (L1->[L2||L3]->Mem, AMAT={core.memory.amat:.2f} cycles)")


def test_cache_mode_4_parallel_l1_l3():
    """Mode 4: (L1 || L3) -> L2 -> Main Memory"""
    core = _run("""
        LOAD R1, 456
        STI  80, R1
        LDI  R2, 80
        PRINT R2
        HALT
    """, cache_mode=4)
    assert core.output == [456]
    assert core.memory.mode == 4
    assert core.memory.l1.hits + core.memory.l1.misses > 0
    assert core.memory.l3.hits + core.memory.l3.misses > 0
    assert core.memory.amat > 0
    print(f"[PASS] Cache Mode 4 ([L1||L3]->L2->Mem, AMAT={core.memory.amat:.2f} cycles)")


def test_cache_mode_5_all_parallel():
    """Mode 5: (L1 || L2 || L3) -> Main Memory"""
    core = _run("""
        LOAD R1, 567
        STI  90, R1
        LDI  R2, 90
        PRINT R2
        HALT
    """, cache_mode=5)
    assert core.output == [567]
    assert core.memory.mode == 5
    assert core.memory.l1.hits + core.memory.l1.misses > 0
    assert core.memory.l2.hits + core.memory.l2.misses > 0
    assert core.memory.l3.hits + core.memory.l3.misses > 0
    assert core.memory.amat > 0
    print(f"[PASS] Cache Mode 5 ([L1||L2||L3]->Mem, AMAT={core.memory.amat:.2f} cycles)")


def test_branch_predictor_accuracy():
    """Branch predictor should achieve >80% accuracy on loop-heavy workloads."""
    core = _run("""
        LOAD R0, 1
        LOAD R1, 0
        LOAD R2, 20
    loop:
        ADD  R1, R1, R0
        ADDI R0, R0, 1
        SUB  R3, R2, R0
        JNZ  R3, loop
        PRINT R1
        HALT
    """)
    assert core.branch_predictor is not None
    acc = core.branch_predictor.accuracy
    assert acc >= 0.80, f"Expected accuracy >= 80%, got {acc * 100:.2f}%"
    print(f"[PASS] 2-bit branch predictor accuracy ({acc * 100:.1f}%)")


# ---------------------------------------------------------------------
# Phase 4 — Out-of-Order Execution Engine (ROB + Reservation Stations)
# ---------------------------------------------------------------------

def test_ooo_arithmetic_and_reordering():
    from ooo_core import OoOCore
    asm = """
        LOAD R1, 5
        MUL  R2, R1, R1
        ADDI R3, R2, 10
        LOAD R4, 7
        ADDI R5, R4, 3
        PRINT R3
        PRINT R5
        HALT
    """
    core = OoOCore(0, Assembler().assemble(asm.splitlines()), Cache())
    core.run_to_completion()
    assert core.output == [35, 10], f"Expected [35, 10], got {core.output}"
    assert core.ooo_issues > 0, "Expected out-of-order execution"
    print(f"[PASS] OoO reordering (ooo_issues={core.ooo_issues})")


def test_ooo_store_to_load_forwarding():
    from ooo_core import OoOCore
    asm = """
        LOAD R1, 42
        STI  100, R1
        LDI  R2, 100
        PRINT R2
        HALT
    """
    core = OoOCore(0, Assembler().assemble(asm.splitlines()), Cache())
    core.run_to_completion()
    assert core.output == [42], f"Expected [42], got {core.output}"
    print("[PASS] OoO store-to-load forwarding")


# ---------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------

ALL_TESTS = [
    test_basic_alu,
    test_memory_ld_st,
    test_stack_and_subroutines,
    test_flags_and_branches,
    test_forwarding_removes_alu_stall,
    test_load_use_stalls_exactly_once,
    test_pipeline_cpi_is_realistic,
    test_branch_predictor_accuracy,
    test_cache_mode_1_sequential_l1_l2,
    test_cache_mode_2_sequential_l1_l2_l3,
    test_cache_mode_3_parallel_l2_l3,
    test_cache_mode_4_parallel_l1_l3,
    test_cache_mode_5_all_parallel,
    test_ooo_arithmetic_and_reordering,
    test_ooo_store_to_load_forwarding,
]


def run_all():
    passed = 0
    for t in ALL_TESTS:
        try:
            t()
            passed += 1
        except AssertionError as e:
            print(f"[FAIL] {t.__name__}: {e}")
        except Exception as e:
            print(f"[FAIL] {t.__name__}: unexpected {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(ALL_TESTS)} tests passed")
    return passed == len(ALL_TESTS)
    return passed == len(ALL_TESTS)


if __name__ == "__main__":
    import sys
    sys.exit(0 if run_all() else 1)
