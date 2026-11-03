"""
Main entry point for the 10-core 64-bit HPC Architecture Simulator.
Runs a 5-stage pipelined processor with forwarding, multi-mode cache hierarchy
(supporting 5 topological cache flows), and benchmarks (Fibonacci, bubble sort, string reverse).

Usage:
    python3 main.py                         # default demo (threaded, Mode 1)
    python3 main.py --cache-mode 2          # sequential 3-level (L1 -> L2 -> L3 -> Mem)
    python3 main.py --cache-mode 3          # parallel L2/L3 (L1 -> [L2 || L3] -> Mem)
    python3 main.py --cache-mode 4          # parallel L1/L3 ([L1 || L3] -> L2 -> Mem)
    python3 main.py --cache-mode 5          # all parallel ([L1 || L2 || L3] -> Mem)
    python3 main.py --mode multiprocess     # multiprocessing scheduler
    python3 main.py --test                  # run regression test suite
"""

import argparse
import json
import sys

from cpu_core import Core
from cache import MemoryHierarchy, BaseCache, normalize_cache_mode, CACHE_MODES
from scheduler import ThreadedScheduler, MultiprocessScheduler
from demo_programs import (
    program_recursive_fibonacci,
    program_bubble_sort,
    program_string_reverse,
)
from performance import gather_metrics, print_report

with open("config.json") as f:
    CFG = json.load(f)

NUM_CORES = CFG["num_cores"]


def build_demo_cores(cache_mode=None, engine="inorder", branch_predictor=True):
    """Create 10 cores with a mix of recursive Fibonacci, bubble sort, and string reverse."""
    mode = normalize_cache_mode(
        cache_mode if cache_mode is not None else CFG.get("cache_mode", 1)
    )

    programs = []
    for i in range(NUM_CORES):
        if i % 3 == 0:
            programs.append(program_recursive_fibonacci(n=5 + (i % 3)))
        elif i % 3 == 1:
            programs.append(program_bubble_sort(seed=i))
        else:
            programs.append(program_string_reverse(seed=i))

    shared_memory = {}
    shared_l2 = BaseCache(
        size=CFG.get("l2_size", 4096),
        line_size=CFG.get("l2_line_size", 16),
        associativity=CFG.get("l2_associativity", 4),
        hit_time=CFG.get("l2_hit_time", 10),
    )
    shared_l3 = BaseCache(
        size=CFG.get("l3_size", 16384),
        line_size=CFG.get("l3_line_size", 16),
        associativity=CFG.get("l3_associativity", 8),
        hit_time=CFG.get("l3_hit_time", 20),
    )

    cores = []
    for i in range(NUM_CORES):
        # Each core receives private L1 cache, while sharing L2, L3, and main memory
        mem_hier = MemoryHierarchy(
            main_memory=shared_memory,
            l2_cache=shared_l2,
            l3_cache=shared_l3,
            cfg=CFG,
            mode=mode,
        )
        if engine == "ooo":
            from ooo_core import OoOCore
            cores.append(OoOCore(i, programs[i], mem_hier))
        else:
            cores.append(Core(i, programs[i], mem_hier, branch_predictor=branch_predictor))

    sys_cache = MemoryHierarchy(
        main_memory=shared_memory,
        l2_cache=shared_l2,
        l3_cache=shared_l3,
        cfg=CFG,
        mode=mode,
    )
    return cores, sys_cache


def main():
    parser = argparse.ArgumentParser(
        description="10-core 64-bit Pipelined CPU Simulator with 5 Cache Memory Flow Modes."
    )
    parser.add_argument(
        "--mode",
        choices=["threaded", "multiprocess"],
        default=CFG.get("scheduler_mode", "threaded"),
        help="Scheduler execution mode (threaded or multiprocess)",
    )
    parser.add_argument(
        "--cache-mode",
        dest="cache_mode",
        default=str(CFG.get("cache_mode", 1)),
        choices=[
            "1", "2", "3", "4", "5",
            "seq2", "seq3", "parallel_l2_l3", "parallel_l1_l3", "all_parallel",
        ],
        help="Cache flow topology mode: 1 (L1->L2->Mem), 2 (L1->L2->L3->Mem), "
             "3 (L1->[L2||L3]->Mem), 4 ([L1||L3]->L2->Mem), 5 ([L1||L2||L3]->Mem)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run the regression test suite and exit",
    )
    parser.add_argument(
        "--engine",
        choices=["inorder", "ooo"],
        default="inorder",
        help="Execution engine: 'inorder' (5-stage pipeline) or 'ooo' (Tomasulo Out-of-Order + ROB)",
    )
    parser.add_argument(
        "--no-branch-predictor",
        action="store_true",
        help="Disable 2-bit branch predictor and BTB (revert to baseline always-not-taken)",
    )
    parser.add_argument(
        "--benchmark-l3",
        action="store_true",
        help="Run L3 cache sensitivity benchmarks across workloads",
    )
    parser.add_argument(
        "--explore-cache",
        action="store_true",
        help="Run Cache Design Space Explorer and generate Pareto frontier report",
    )
    args = parser.parse_args()

    if args.test:
        from test_suite import run_all
        success = run_all()
        sys.exit(0 if success else 1)

    if args.benchmark_l3:
        import benchmark_l3
        benchmark_l3.main()
        return

    if args.explore_cache:
        import design_explorer
        design_explorer.main()
        return

    branch_pred = not args.no_branch_predictor
    cores, cache = build_demo_cores(
        cache_mode=args.cache_mode,
        engine=args.engine,
        branch_predictor=branch_pred,
    )

    print(
        f"\n>>> Starting 10-core 64-bit CPU simulator <<<\n"
        f"    Engine     : {args.engine.upper()} ({'5-Stage Pipeline' if args.engine == 'inorder' else 'Tomasulo OoO + ROB'})\n"
        f"    Scheduler  : {args.mode}\n"
        f"    Cache Flow : Mode [{cache.mode}] {cache.mode_name}\n"
        f"    Branch Pred: {'2-bit Saturating Counter + BTB' if branch_pred else 'Disabled (Always Not-Taken)'}\n"
    )

    if args.mode == "threaded":
        sched = ThreadedScheduler(cores)
        cycles = sched.run()
        for core in cores:
            print(f"Core {core.core_id:2d} output: {core.output}")
    else:
        sched = MultiprocessScheduler(cores)
        results = sched.run()

        # Update parent Core objects from multiprocess worker results
        for core in cores:
            r = results.get(core.core_id)
            if r is not None:
                core.output = r["output"]
                core.cycles = r["cycles"]
                core.instructions = r["instructions"]
                core.stalls = r.get("stalls", 0)
                core.flushes = r.get("flushes", 0)
                core.memory.l1.hits = r.get("l1_hits", 0)
                core.memory.l1.misses = r.get("l1_misses", 0)
                if hasattr(core.memory, "l2") and core.memory.l2:
                    core.memory.l2.hits = r.get("l2_hits", 0)
                    core.memory.l2.misses = r.get("l2_misses", 0)
                if hasattr(core.memory, "l3") and core.memory.l3:
                    core.memory.l3.hits = r.get("l3_hits", 0)
                    core.memory.l3.misses = r.get("l3_misses", 0)
                core.memory.total_read_latency = r.get("total_read_latency", 0)
                core.memory.total_reads = r.get("total_reads", 0)
                core.halted = True
                print(f"Core {core.core_id:2d} output: {core.output}")

        # In multiprocess mode, critical path cycles equals slowest core's cycle count
        cycles = max((c.cycles for c in cores), default=0)

        # Sum cache hits and misses reported by child processes into system cache
        cache.l1.hits = sum(r.get("l1_hits", 0) for r in results.values())
        cache.l1.misses = sum(r.get("l1_misses", 0) for r in results.values())
        if hasattr(cache, "l2") and cache.l2:
            cache.l2.hits = sum(r.get("l2_hits", 0) for r in results.values())
            cache.l2.misses = sum(r.get("l2_misses", 0) for r in results.values())
        if hasattr(cache, "l3") and cache.l3:
            cache.l3.hits = sum(r.get("l3_hits", 0) for r in results.values())
            cache.l3.misses = sum(r.get("l3_misses", 0) for r in results.values())
        cache.total_read_latency = sum(r.get("total_read_latency", 0) for r in results.values())
        cache.total_reads = sum(r.get("total_reads", 0) for r in results.values())

    metrics = gather_metrics(cores, cache, cycles)
    print_report(metrics)


if __name__ == "__main__":
    main()
