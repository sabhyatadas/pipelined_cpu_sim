"""
Cache Hierarchy Design Space Explorer.

Performs multi-dimensional design space sweeps across L1, L2, and L3 cache
configurations (sizes, associativities, latencies).
Computes Silicon Area Cost using an SRAM + Tag array physical model,
simulates AMAT, and extracts the Pareto Frontier (optimal Area vs. AMAT trade-offs).
Generates an ASCII visualization and an interactive HTML report artifact.
"""

import copy
import csv
import json
import math
import os

from cpu_core import Core
from cache import MemoryHierarchy, BaseCache
from scheduler import ThreadedScheduler
from performance import gather_metrics
from demo_programs import (
    program_recursive_fibonacci,
    program_bubble_sort,
    program_string_reverse,
)

with open("config.json") as f:
    BASE_CFG = json.load(f)


def calculate_cache_area(size_bytes, associativity, line_size=16, addr_bits=64):
    """SRAM + Tag Array physical area estimation model in Gate Equivalents (kGE).

    Formulation:
      - Sets = Size / (LineSize * Assoc)
      - Tag bits per block = AddrBits - log2(Sets) - log2(LineSize) + 2 (valid + dirty)
      - Data bits per block = LineSize * 8
      - Area scaling = (Total Bits) * (1 + 0.08 * log2(Assoc)) [comparator & mux routing overhead]
    """
    assoc = max(1, associativity)
    num_sets = max(1, size_bytes // (line_size * assoc))
    set_bits = int(math.ceil(math.log2(num_sets))) if num_sets > 1 else 1
    offset_bits = int(math.ceil(math.log2(line_size)))

    tag_bits = max(1, addr_bits - set_bits - offset_bits) + 2  # valid + dirty
    data_bits = line_size * 8  # 128 bits
    bits_per_line = data_bits + tag_bits

    total_bits = num_sets * assoc * bits_per_line
    # Associativity logic overhead (comparators, multiplexers, routing)
    assoc_overhead = 1.0 + 0.08 * math.log2(assoc) if assoc > 1 else 1.0

    # 1 SRAM cell ~ 1.5 Gate Equivalents (GE); return in kGE (kilo Gate Equivalents)
    area_kge = (total_bits * 1.5 * assoc_overhead) / 1000.0
    return round(area_kge, 2)


def calculate_total_silicon_area(l1_size, l1_assoc, l2_size, l2_assoc, l3_size, l3_assoc, num_cores=10):
    """Total system cache area: (10 * Private L1) + Shared L2 + Shared L3."""
    a_l1 = calculate_cache_area(l1_size, l1_assoc)
    a_l2 = calculate_cache_area(l2_size, l2_assoc)
    a_l3 = calculate_cache_area(l3_size, l3_assoc)
    total_area = (num_cores * a_l1) + a_l2 + a_l3
    return round(total_area, 2)


def evaluate_design_point(l1_size, l1_assoc, l2_size, l2_assoc, l3_size, l3_assoc):
    """Run multi-core simulation to evaluate AMAT for a specific cache configuration."""
    cfg = copy.deepcopy(BASE_CFG)
    cfg["cache_size"] = l1_size
    cfg["cache_associativity"] = l1_assoc
    cfg["l2_size"] = l2_size
    cfg["l2_associativity"] = l2_assoc
    cfg["l3_size"] = l3_size
    cfg["l3_associativity"] = l3_assoc
    cfg["cache_mode"] = 2

    num_cores = cfg.get("num_cores", 10)
    programs = []
    for i in range(num_cores):
        if i % 3 == 0:
            programs.append(program_recursive_fibonacci(n=5 + (i % 3)))
        elif i % 3 == 1:
            programs.append(program_bubble_sort(seed=i))
        else:
            programs.append(program_string_reverse(seed=i))

    shared_memory = {}
    shared_l2 = BaseCache(
        size=l2_size,
        line_size=cfg.get("l2_line_size", 16),
        associativity=l2_assoc,
        hit_time=cfg.get("l2_hit_time", 10),
    )
    shared_l3 = BaseCache(
        size=l3_size,
        line_size=cfg.get("l3_line_size", 16),
        associativity=l3_assoc,
        hit_time=cfg.get("l3_hit_time", 20),
    )

    cores = []
    for i in range(num_cores):
        mem_hier = MemoryHierarchy(
            main_memory=shared_memory,
            l2_cache=shared_l2,
            l3_cache=shared_l3,
            cfg=cfg,
            mode=2,
        )
        cores.append(Core(i, programs[i], mem_hier))

    sys_cache = MemoryHierarchy(
        main_memory=shared_memory,
        l2_cache=shared_l2,
        l3_cache=shared_l3,
        cfg=cfg,
        mode=2,
    )

    sched = ThreadedScheduler(cores)
    cycles = sched.run()
    metrics = gather_metrics(cores, sys_cache, cycles)

    area = calculate_total_silicon_area(
        l1_size, l1_assoc, l2_size, l2_assoc, l3_size, l3_assoc, num_cores=num_cores
    )

    return {
        "l1_size": l1_size,
        "l1_assoc": l1_assoc,
        "l2_size": l2_size,
        "l2_assoc": l2_assoc,
        "l3_size": l3_size,
        "l3_assoc": l3_assoc,
        "area_kge": area,
        "amat": metrics["amat"],
        "cpi": metrics["aggregate_cpi"],
        "l1_hit_rate": metrics["l1_hit_rate"],
        "l2_hit_rate": metrics["l2_hit_rate"],
        "l3_hit_rate": metrics["l3_hit_rate"],
    }


def find_pareto_frontier(points):
    """Find the set of Pareto-optimal points minimizing both Area and AMAT."""
    # Sort primarily by area ascending, secondarily by amat ascending
    sorted_pts = sorted(points, key=lambda x: (x["area_kge"], x["amat"]))
    pareto = []
    min_amat_so_far = float("inf")

    for p in sorted_pts:
        if p["amat"] < min_amat_so_far:
            pareto.append(p)
            min_amat_so_far = p["amat"]

    return pareto


def run_design_space_sweep():
    """Systematically explore combinations of L1, L2, L3 configurations."""
    print("\n" + "=" * 76)
    print("  CACHE HIERARCHY DESIGN SPACE EXPLORATION & PARETO ANALYSIS")
    print("=" * 76)
    print("  Running multi-dimensional parameter sweep across L1/L2/L3...")

    # Representative search space grid
    l1_configs = [(512, 1), (1024, 2), (2048, 4)]
    l2_configs = [(2048, 2), (4096, 4), (8192, 8)]
    l3_configs = [(8192, 4), (16384, 8), (32768, 8), (65536, 16)]

    all_points = []
    total_evals = len(l1_configs) * len(l2_configs) * len(l3_configs)
    count = 0

    for l1_s, l1_a in l1_configs:
        for l2_s, l2_a in l2_configs:
            for l3_s, l3_a in l3_configs:
                count += 1
                pt = evaluate_design_point(l1_s, l1_a, l2_s, l2_a, l3_s, l3_a)
                all_points.append(pt)
                print(
                    f"  [{count:2d}/{total_evals}] L1:{l1_s}B/{l1_a}w | "
                    f"L2:{l2_s//1024}KB/{l2_a}w | L3:{l3_s//1024}KB/{l3_a}w ──▶ "
                    f"Area: {pt['area_kge']:6.1f} kGE | AMAT: {pt['amat']:5.2f} cyc"
                )

    # Export to CSV
    csv_file = "cache_design_space.csv"
    with open(csv_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_points[0].keys()))
        writer.writeheader()
        writer.writerows(all_points)
    print(f"\n[✓] Exported all {len(all_points)} design points to '{csv_file}'")

    pareto_frontier = find_pareto_frontier(all_points)
    return all_points, pareto_frontier


def print_pareto_report(all_points, pareto):
    print("\n" + "=" * 76)
    print("  PARETO FRONTIER: OPTIMAL AREA vs. AMAT DESIGN POINTS")
    print("=" * 76)
    print(f"  {'#':<3} {'L1':<12} {'L2':<12} {'L3':<14} {'Area (kGE)':<12} {'AMAT (cyc)':<12} {'Efficiency'}")
    print("  " + "-" * 72)

    best_eff = 0
    best_idx = 0
    for idx, p in enumerate(pareto, 1):
        l1_str = f"{p['l1_size']}B/{p['l1_assoc']}w"
        l2_str = f"{p['l2_size']//1024}KB/{p['l2_assoc']}w"
        l3_str = f"{p['l3_size']//1024}KB/{p['l3_assoc']}w"
        # Efficiency = 1 / (Area * AMAT) * 1e5
        eff = 1.0 / (p["area_kge"] * p["amat"]) * 1e4
        marker = ""
        if eff > best_eff:
            best_eff = eff
            best_idx = idx

        print(
            f"  {idx:<3d} {l1_str:<12} {l2_str:<12} {l3_str:<14} "
            f"{p['area_kge']:<12.1f} {p['amat']:<12.4f} {eff:6.2f}"
        )

    print("  " + "-" * 72)
    sweet_spot = pareto[best_idx - 1]
    print(
        f"\n  ★ RECOMMENDED SWEET SPOT (Design #{best_idx}):\n"
        f"    • L1 Cache : {sweet_spot['l1_size']} B ({sweet_spot['l1_assoc']}-way)\n"
        f"    • L2 Cache : {sweet_spot['l2_size'] // 1024} KB ({sweet_spot['l2_assoc']}-way)\n"
        f"    • L3 Cache : {sweet_spot['l3_size'] // 1024} KB ({sweet_spot['l3_assoc']}-way)\n"
        f"    • Area Cost: {sweet_spot['area_kge']} kGE\n"
        f"    • AMAT     : {sweet_spot['amat']} cycles\n"
    )

    # ASCII Scatter Plot
    print("  PARETO FRONTIER VISUALIZATION (AMAT vs Area):")
    print("  AMAT (cyc) ↑")
    min_area = min(p["area_kge"] for p in all_points)
    max_area = max(p["area_kge"] for p in all_points)
    min_amat = min(p["amat"] for p in all_points)
    max_amat = max(p["amat"] for p in all_points)

    grid_h = 10
    grid_w = 40
    grid = [[" " for _ in range(grid_w)] for _ in range(grid_h)]

    # Plot all points as '.'
    for p in all_points:
        col = int((p["area_kge"] - min_area) / (max_area - min_area + 1e-6) * (grid_w - 1))
        row = int((max_amat - p["amat"]) / (max_amat - min_amat + 1e-6) * (grid_h - 1))
        grid[row][col] = "·"

    # Plot Pareto points as '★'
    for p in pareto:
        col = int((p["area_kge"] - min_area) / (max_area - min_area + 1e-6) * (grid_w - 1))
        row = int((max_amat - p["amat"]) / (max_amat - min_amat + 1e-6) * (grid_h - 1))
        grid[row][col] = "★"

    for r_idx, row in enumerate(grid):
        val = max_amat - (r_idx / (grid_h - 1)) * (max_amat - min_amat)
        print(f"  {val:4.1f} | {''.join(row)}")
    print("       +" + "-" * grid_w + "▶ Area Cost (kGE)")
    print(f"        {min_area:<15.0f}                     {max_area:>15.0f}\n")
    print("  Legend:  ★ = Pareto Frontier (Optimal)    · = Suboptimal design point")
    print("=" * 76 + "\n")


def generate_interactive_html(all_points, pareto, out_path="cache_design_pareto.html"):
    """Generate interactive SVG/HTML Pareto frontier chart with tooltips."""
    points_json = json.dumps(all_points)
    pareto_json = json.dumps(pareto)

    html_content = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Cache Hierarchy Design Explorer — Pareto Frontier</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    body {{ background: #0f172a; color: #f8fafc; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .dot {{ cursor: pointer; transition: all 0.15s ease; }}
    .dot:hover {{ r: 7; filter: drop-shadow(0 0 6px #38bdf8); }}
    .pareto-dot {{ r: 5; fill: #38bdf8; stroke: #0284c7; stroke-width: 1.5; }}
    .pareto-dot:hover {{ r: 8; fill: #fbbf24; }}
    .subopt-dot {{ r: 3.5; fill: #64748b; opacity: 0.6; }}
    .tooltip {{
      position: absolute; display: none; background: #1e293b; border: 1px solid #334155;
      border-radius: 8px; padding: 10px 14px; font-size: 12px; pointer-events: none;
      box-shadow: 0 8px 24px rgba(0,0,0,0.5); z-index: 50; line-height: 1.5;
    }}
  </style>
</head>
<body class="p-6">
  <div class="max-w-5xl mx-auto">
    <div class="mb-4">
      <h1 class="text-xl font-bold text-sky-400">Cache Hierarchy Design Space Explorer</h1>
      <p class="text-sm text-slate-400">Multi-core L1 / L2 / L3 Design Sweep & Pareto Frontier (Silicon Area vs. AMAT)</p>
    </div>

    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5 mb-6 shadow-xl relative">
      <div id="tooltip" class="tooltip"></div>
      <svg id="chart" viewBox="0 0 850 450" class="w-full" style="max-height: 55vh;"></svg>
      <div class="flex items-center justify-between text-xs text-slate-400 mt-2 px-4">
        <div>Low Area (Cheaper) ◀</div>
        <div class="flex gap-4">
          <span><span class="inline-block w-3 h-3 rounded-full bg-sky-400 mr-1.5 align-middle"></span>Pareto Optimal (Frontier)</span>
          <span><span class="inline-block w-3 h-3 rounded-full bg-slate-500 mr-1.5 align-middle"></span>Suboptimal Design Points</span>
        </div>
        <div>▶ High Area (Expensive)</div>
      </div>
    </div>

    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5">
      <h2 class="text-sm font-semibold text-slate-200 mb-2">Pareto Optimal Configurations</h2>
      <div class="overflow-x-auto text-xs">
        <table class="w-full text-left">
          <thead>
            <tr class="text-slate-400 border-b border-slate-800 pb-2">
              <th class="py-2">Design</th>
              <th>L1 (Private)</th>
              <th>L2 (Shared)</th>
              <th>L3 (Shared)</th>
              <th>Silicon Area (kGE)</th>
              <th>AMAT (cycles)</th>
              <th>CPI</th>
            </tr>
          </thead>
          <tbody id="pareto-table" class="divide-y divide-slate-800/60 text-slate-300">
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const allPts = {points_json};
    const paretoPts = {pareto_json};
    const tooltip = document.getElementById('tooltip');

    const svg = document.getElementById('chart');
    const margin = {{ top: 40, right: 40, bottom: 50, left: 70 }};
    const width = 850 - margin.left - margin.right;
    const height = 450 - margin.top - margin.bottom;

    const minArea = Math.min(...allPts.map(p => p.area_kge)) * 0.95;
    const maxArea = Math.max(...allPts.map(p => p.area_kge)) * 1.05;
    const minAmat = Math.min(...allPts.map(p => p.amat)) * 0.95;
    const maxAmat = Math.max(...allPts.map(p => p.amat)) * 1.05;

    function scaleX(val) {{ return margin.left + ((val - minArea) / (maxArea - minArea)) * width; }}
    function scaleY(val) {{ return margin.top + height - ((val - minAmat) / (maxAmat - minAmat)) * height; }}

    // Draw axes
    let svgHtml = `
      <defs>
        <linearGradient id="curveGrad" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="#38bdf8" />
          <stop offset="100%" stop-color="#fbbf24" />
        </linearGradient>
      </defs>
      <line x1="${{margin.left}}" y1="${{margin.top + height}}" x2="${{margin.left + width}}" y2="${{margin.top + height}}" stroke="#334155" stroke-width="1.5"/>
      <line x1="${{margin.left}}" y1="${{margin.top}}" x2="${{margin.left}}" y2="${{margin.top + height}}" stroke="#334155" stroke-width="1.5"/>
      <text x="${{margin.left + width / 2}}" y="${{margin.top + height + 38}}" fill="#94a3b8" font-size="11" text-anchor="middle">Silicon Area Cost (kilo Gate Equivalents)</text>
      <text x="${{-margin.top - height / 2}}" y="${{margin.left - 45}}" fill="#94a3b8" font-size="11" text-anchor="middle" transform="rotate(-90)">Average Memory Access Time (AMAT, cycles)</text>
    `;

    // Draw grid lines
    for (let i = 0; i <= 5; i++) {{
      const aVal = minArea + (i / 5) * (maxArea - minArea);
      const x = scaleX(aVal);
      svgHtml += `<line x1="${{x}}" y1="${{margin.top}}" x2="${{x}}" y2="${{margin.top + height}}" stroke="#1e293b" stroke-dasharray="3,3"/>`;
      svgHtml += `<text x="${{x}}" y="${{margin.top + height + 16}}" fill="#64748b" font-size="10" text-anchor="middle">${{aVal.toFixed(0)}}</text>`;

      const mVal = minAmat + (i / 5) * (maxAmat - minAmat);
      const y = scaleY(mVal);
      svgHtml += `<line x1="${{margin.left}}" y1="${{y}}" x2="${{margin.left + width}}" y2="${{y}}" stroke="#1e293b" stroke-dasharray="3,3"/>`;
      svgHtml += `<text x="${{margin.left - 10}}" y="${{y + 3}}" fill="#64748b" font-size="10" text-anchor="end">${{mVal.toFixed(2)}}</text>`;
    }}

    // Draw Pareto line
    let pPath = "M " + scaleX(paretoPts[0].area_kge) + " " + scaleY(paretoPts[0].amat);
    for (let i = 1; i < paretoPts.length; i++) {{
      pPath += " L " + scaleX(paretoPts[i].area_kge) + " " + scaleY(paretoPts[i].amat);
    }}
    svgHtml += `<path d="${{pPath}}" fill="none" stroke="url(#curveGrad)" stroke-width="2.5" stroke-dasharray="5,2" opacity="0.85"/>`;

    // Draw all points
    allPts.forEach(p => {{
      const isPareto = paretoPts.some(pt => pt.area_kge === p.area_kge && pt.amat === p.amat);
      if (!isPareto) {{
        svgHtml += `<circle class="dot subopt-dot" cx="${{scaleX(p.area_kge)}}" cy="${{scaleY(p.amat)}}"
          data-info="<b>Suboptimal Design</b><br/>L1: ${{p.l1_size}}B (${{p.l1_assoc}}w)<br/>L2: ${{p.l2_size/1024}}KB (${{p.l2_assoc}}w)<br/>L3: ${{p.l3_size/1024}}KB (${{p.l3_assoc}}w)<br/>Area: ${{p.area_kge}} kGE<br/>AMAT: ${{p.amat.toFixed(3)}} cyc"/>`;
      }}
    }});

    // Draw Pareto points on top
    paretoPts.forEach((p, idx) => {{
      svgHtml += `<circle class="dot pareto-dot" cx="${{scaleX(p.area_kge)}}" cy="${{scaleY(p.amat)}}"
        data-info="<b class='text-sky-400'>★ Pareto Optimal #${{idx+1}}</b><br/>L1: ${{p.l1_size}}B (${{p.l1_assoc}}w)<br/>L2: ${{p.l2_size/1024}}KB (${{p.l2_assoc}}w)<br/>L3: ${{p.l3_size/1024}}KB (${{p.l3_assoc}}w)<br/>Area: ${{p.area_kge}} kGE<br/>AMAT: ${{p.amat.toFixed(3)}} cyc<br/>CPI: ${{p.cpi.toFixed(3)}}"/>`;
    }});

    svg.innerHTML = svgHtml;

    // Hover tooltip handling
    document.querySelectorAll('.dot').forEach(el => {{
      el.addEventListener('mousemove', e => {{
        tooltip.innerHTML = el.getAttribute('data-info');
        tooltip.style.left = (e.pageX + 15) + 'px';
        tooltip.style.top = (e.pageY - 20) + 'px';
        tooltip.style.display = 'block';
      }});
      el.addEventListener('mouseleave', () => {{ tooltip.style.display = 'none'; }});
    }});

    // Populate Pareto Table
    const tbody = document.getElementById('pareto-table');
    let tRows = "";
    paretoPts.forEach((p, idx) => {{
      tRows += `
        <tr class="hover:bg-slate-800/40">
          <td class="py-2 font-bold text-sky-400">#${{idx+1}}</td>
          <td>${{p.l1_size}}B (${{p.l1_assoc}}-way)</td>
          <td>${{p.l2_size/1024}}KB (${{p.l2_assoc}}-way)</td>
          <td>${{p.l3_size/1024}}KB (${{p.l3_assoc}}-way)</td>
          <td class="text-amber-400 font-semibold">${{p.area_kge}}</td>
          <td class="text-emerald-400 font-semibold">${{p.amat.toFixed(3)}}</td>
          <td>${{p.cpi.toFixed(3)}}</td>
        </tr>
      `;
    }});
    tbody.innerHTML = tRows;
  </script>
</body>
</html>
"""
    with open(out_path, "w") as f:
        f.write(html_content)
    print(f"[✓] Generated interactive Pareto Frontier HTML artifact: '{out_path}'")


def main():
    all_points, pareto = run_design_space_sweep()
    print_pareto_report(all_points, pareto)
    generate_interactive_html(all_points, pareto, "cache_design_pareto.html")


if __name__ == "__main__":
    main()
