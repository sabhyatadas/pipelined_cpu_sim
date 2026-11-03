"""
Collect and report performance metrics for the multi-core CPU simulator.
Calculates Aggregate CPI, Per-Core CPI, L1/L2/L3 Hit Rates,
and Average Memory Access Time (AMAT) across configurable cache topologies.
"""

import json

with open("config.json") as f:
    CFG = json.load(f)


def gather_metrics(cores, cache, cycles):
    """Return a dictionary of aggregate metrics across all cores and cache levels."""
    total_instr = sum(c.instructions for c in cores)
    total_cycles = sum(c.cycles for c in cores)
    aggregate_cpi = total_cycles / total_instr if total_instr else 0.0

    total_stalls = sum(c.stalls for c in cores)
    total_flushes = sum(c.flushes for c in cores)

    # Branch predictor statistics
    total_branch_hits = sum(getattr(c, "predictor_hits", 0) for c in cores)
    total_branch_misses = sum(getattr(c, "predictor_misses", 0) for c in cores)
    total_branch_preds = total_branch_hits + total_branch_misses
    branch_acc = total_branch_hits / total_branch_preds if total_branch_preds else 0.0

    # L1 cache stats aggregated across private L1s
    l1_hits = sum(c.memory.l1.hits for c in cores)
    l1_misses = sum(c.memory.l1.misses for c in cores)
    if hasattr(cache, "l1") and cache.l1.hits > 0 and l1_hits == 0:
        l1_hits = cache.l1.hits
        l1_misses = cache.l1.misses

    l1_total = l1_hits + l1_misses
    l1_hit_rate = l1_hits / l1_total if l1_total else 0.0
    l1_miss_rate = l1_misses / l1_total if l1_total else 0.0

    # L2 cache stats from shared L2
    l2_hits = cache.l2.hits if hasattr(cache, "l2") else getattr(cache, "l2_hits", 0)
    l2_misses = (
        cache.l2.misses if hasattr(cache, "l2") else getattr(cache, "l2_misses", 0)
    )
    if l2_hits == 0 and l2_misses == 0:
        l2_hits = sum(getattr(c.memory.l2, "hits", 0) for c in cores)
        l2_misses = sum(getattr(c.memory.l2, "misses", 0) for c in cores)
    l2_total = l2_hits + l2_misses
    l2_hit_rate = l2_hits / l2_total if l2_total else 0.0
    l2_miss_rate = l2_misses / l2_total if l2_total else 0.0

    # L3 cache stats (for topologies 2..5)
    has_l3 = hasattr(cache, "l3") or any(hasattr(c.memory, "l3") for c in cores)
    l3_hits = cache.l3.hits if hasattr(cache, "l3") else getattr(cache, "l3_hits", 0)
    l3_misses = (
        cache.l3.misses if hasattr(cache, "l3") else getattr(cache, "l3_misses", 0)
    )
    if l3_hits == 0 and l3_misses == 0 and has_l3:
        l3_hits = sum(getattr(c.memory.l3, "hits", 0) for c in cores)
        l3_misses = sum(getattr(c.memory.l3, "misses", 0) for c in cores)
    l3_total = l3_hits + l3_misses
    l3_hit_rate = l3_hits / l3_total if l3_total else 0.0
    l3_miss_rate = l3_misses / l3_total if l3_total else 0.0

    # Mode information
    cache_mode = getattr(cache, "mode", CFG.get("cache_mode", 1))
    mode_name = getattr(cache, "mode_name", f"Mode {cache_mode}")
    mode_diagram = getattr(cache, "mode_diagram", "")

    # AMAT: Empirical across all core reads if available, else analytical
    tot_lat = sum(getattr(c.memory, "total_read_latency", 0) for c in cores)
    tot_reads = sum(getattr(c.memory, "total_reads", 0) for c in cores)
    if tot_reads > 0:
        amat = tot_lat / tot_reads
    elif hasattr(cache, "amat"):
        amat = cache.amat
    else:
        l1_hit_time = getattr(cache, "l1_hit_time", CFG.get("l1_hit_time", 1))
        l2_hit_time = getattr(cache, "l2_hit_time", CFG.get("l2_hit_time", 10))
        mem_penalty = getattr(cache, "mem_penalty", CFG.get("mem_penalty", 50))
        amat = l1_hit_time + l1_miss_rate * (
            l2_hit_time + l2_miss_rate * mem_penalty
        )

    metrics = {
        "total_cycles": cycles,
        "sum_core_cycles": total_cycles,
        "total_instructions": total_instr,
        "aggregate_cpi": round(aggregate_cpi, 4),
        "total_stalls": total_stalls,
        "total_flushes": total_flushes,
        "branch_predictions": total_branch_preds,
        "branch_hits": total_branch_hits,
        "branch_misses": total_branch_misses,
        "branch_accuracy": round(branch_acc, 4),
        "cache_mode": cache_mode,
        "mode_name": mode_name,
        "mode_diagram": mode_diagram,
        "l1_hits": l1_hits,
        "l1_misses": l1_misses,
        "l1_hit_rate": round(l1_hit_rate, 4),
        "l2_hits": l2_hits,
        "l2_misses": l2_misses,
        "l2_hit_rate": round(l2_hit_rate, 4),
        "has_l3": has_l3 and cache_mode in (2, 3, 4, 5),
        "l3_hits": l3_hits,
        "l3_misses": l3_misses,
        "l3_hit_rate": round(l3_hit_rate, 4),
        "amat": round(amat, 4),
        "per_core": [],
    }

    for c in cores:
        metrics["per_core"].append(
            {
                "core_id": c.core_id,
                "cycles": c.cycles,
                "instructions": c.instructions,
                "cpi": round(c.cycles / c.instructions, 4) if c.instructions else 0.0,
                "stalls": c.stalls,
                "flushes": c.flushes,
            }
        )

    # Sorted by instructions descending (busiest cores first)
    metrics["per_core"] = sorted(
        metrics["per_core"], key=lambda x: x["instructions"], reverse=True
    )

    return metrics


def print_report(metrics):
    print("=" * 68)
    print("  HIGH-PERFORMANCE CPU SIMULATOR – ARCHITECTURE REPORT")
    print("=" * 68)
    print(f"  Critical-path cycles  : {metrics['total_cycles']}")
    print(f"  Total instructions    : {metrics['total_instructions']}")
    print(f"  Aggregate CPI         : {metrics['aggregate_cpi']:.4f}")
    print(f"  Pipeline Stalls       : {metrics['total_stalls']}")
    print(f"  Branch Flushes        : {metrics['total_flushes']}")
    if metrics.get("branch_predictions", 0) > 0:
        print(
            f"  Branch Predictor (2-bit): Accuracy={metrics['branch_accuracy'] * 100:.2f}% "
            f"(Hits={metrics['branch_hits']}, Mispredicts={metrics['branch_misses']})"
        )
    print("-" * 68)
    print("  CACHE HIERARCHY & AMAT METRICS:")
    print(f"  Flow Mode [{metrics['cache_mode']}]: {metrics['mode_name']}")
    if metrics["mode_diagram"]:
        for line in metrics["mode_diagram"].splitlines():
            print(f"    {line}")
    print(
        f"  L1 Cache (Private)    : Hits={metrics['l1_hits']:<5d} Misses={metrics['l1_misses']:<5d} Hit Rate={metrics['l1_hit_rate'] * 100:.2f}%"
    )
    print(
        f"  L2 Cache (Shared)     : Hits={metrics['l2_hits']:<5d} Misses={metrics['l2_misses']:<5d} Hit Rate={metrics['l2_hit_rate'] * 100:.2f}%"
    )
    if metrics["has_l3"]:
        print(
            f"  L3 Cache (Shared)     : Hits={metrics['l3_hits']:<5d} Misses={metrics['l3_misses']:<5d} Hit Rate={metrics['l3_hit_rate'] * 100:.2f}%"
        )
    print(f"  AMAT                  : {metrics['amat']:.4f} cycles")
    print("-" * 68)
    print("  Per-core breakdown (sorted by instructions):")
    for pc in metrics["per_core"]:
        print(
            f"    Core {pc['core_id']:2d} | "
            f"cycles={pc['cycles']:5d} | "
            f"instr={pc['instructions']:5d} | "
            f"CPI={pc['cpi']:.4f} | "
            f"stalls={pc['stalls']:2d} | "
            f"flushes={pc['flushes']:2d}"
        )
    print("=" * 68)
