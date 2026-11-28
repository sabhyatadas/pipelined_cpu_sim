# pipelined-cpu-sim

A configurable 10-core 64-bit CPU simulator with in-order pipelining, Tomasulo out-of-order execution, multi-mode cache hierarchies, and Pareto design space exploration. Written from scratch in pure Python with zero external dependencies.

---

## Table of Contents

- [Motivation and Design Goals](#motivation-and-design-goals)
- [Interactive Visualizations](#interactive-visualizations)
- [System Architecture](#system-architecture)
  - [System Layout](#system-layout)
  - [Instruction Set Architecture (ISA)](#instruction-set-architecture-isa)
  - [Instruction Encoding (32-bit)](#instruction-encoding-32-bit)
  - [5-Stage In-Order Pipeline](#5-stage-in-order-pipeline)
  - [Branch Prediction Unit](#branch-prediction-unit)
  - [Out-of-Order Execution Engine (Tomasulo + ROB)](#out-of-order-execution-engine-tomasulo--rob)
  - [Cache Hierarchy and 5 Flow Topologies](#cache-hierarchy-and-5-flow-topologies)
  - [Scheduler Concurrency Models](#scheduler-concurrency-models)
- [Design Space Exploration and Pareto Frontier](#design-space-exploration-and-pareto-frontier)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [Requirements](#requirements)
  - [Quickstart](#quickstart)
  - [Running the Regression Test Suite](#running-the-regression-test-suite)
  - [CLI Flags Reference](#cli-flags-reference)
  - [Hardware Configuration](#hardware-configuration)
- [Workload Benchmarks](#workload-benchmarks)
- [Sample Execution Outputs](#sample-execution-outputs)
- [Verification Coverage](#verification-coverage)
- [Technical Reports](#technical-reports)
- [Roadmap](#roadmap)
- [License](#license)

---

## Motivation and Design Goals

Most computer architecture simulators fall into two extremes:

1. **High-level toy simulators**: Single-cycle interpreters with trivial ALU operations, flat memory models, and no representation of clock edges, hazards, or latches.
2. **Production-grade frameworks (gem5, SimpleScalar, ChampSim)**: Cycle-accurate simulators offering industrial fidelity at the cost of immense complexity, steep learning curves, and millions of lines of C++ code that make rapid experimentation difficult.

I built this simulator to bridge that gap. The goal was to construct a completely transparent, cycle-by-cycle multi-core simulator where every clock edge, pipeline latch, reservation station slot, reorder buffer entry, and cache set can be inspected and reasoned about directly. 

The simulator models the hardware-software stack end-to-end:
- Converting human-readable assembly into packed 32-bit binary words through a two-pass assembler.
- Clocking an in-order 5-stage pipeline with forwarding paths and hazard interlocks.
- Providing an alternative dynamic scheduling core implementing Tomasulo's algorithm with register renaming and in-order retirement.
- Modeling multi-level private and shared cache banks across five distinct routing flows.
- Measuring silicon area in gate equivalents to study architectural trade-offs along an empirical Pareto frontier.

---

## Interactive Visualizations

The repository includes standalone, zero-dependency interactive HTML artifacts with embedded SVG graphics and styling:

- **System Micro-Architecture Schematic**:  
  [Open Architecture Diagram](https://sabhyatadas.github.io/pipelined_cpu_sim/hpc_architecture_diagram.html)  
  *(Alternative mirror: [HTMLPreview link](https://htmlpreview.github.io/?https://github.com/sabhyatadas/pipelined_cpu_sim/blob/main/hpc_architecture_diagram.html) or open `hpc_architecture_diagram.html` locally in any browser)*  
  Interactive system diagram illustrating clock paths, latch registers, dual execution backends, cache interconnects, and pipeline stages with hoverable component descriptions.

- **Pareto Frontier Design Space Explorer**:  
  [Open Pareto Frontier Visualizer](https://sabhyatadas.github.io/pipelined_cpu_sim/cache_design_pareto.html)  
  *(Alternative mirror: [HTMLPreview link](https://htmlpreview.github.io/?https://github.com/sabhyatadas/pipelined_cpu_sim/blob/main/cache_design_pareto.html) or open `cache_design_pareto.html` locally in any browser)*  
  Interactive trade-off curve plotting silicon area (kGE) against Average Memory Access Time (AMAT) across 36 evaluated cache configurations.

---

## System Architecture

### System Layout

```
main.py
  |
  +--> build_demo_cores()
  |      |
  |      +-- Assembler (assembler.py): 2-pass assembly -> List[int32]
  |      +-- Workloads (demo_programs.py): Fibonacci, Bubble Sort, String Reverse
  |      +-- 10 x Core Instances: Private L1 banks per core
  |
  +--> Scheduler (scheduler.py): Threaded or Multiprocess execution
  |      |
  |      +-- Execution Engine Choice:
  |      |     [1] In-Order Core (cpu_core.py)
  |      |           5-stage pipeline: IF -> ID -> EX -> MEM -> WB
  |      |           ALU forwarding + load-use hazard bubble unit
  |      |           2-bit bimodal saturating branch predictor + BTB
  |      |     [2] Out-of-Order Core (ooo_core.py)
  |      |           Tomasulo algorithm: RAT renaming + RS + CDB + ROB
  |      |           Store-to-load forwarding + in-order retirement
  |      |
  |      +-- Memory Hierarchy (cache.py)
  |            Private L1 -> Shared L2 -> Shared L3 -> Main Memory (64 KB)
  |            5 configurable lookup topologies (sequential vs parallel)
  |
  +--> Performance Analyzer (performance.py)
  |      Aggregates CPI, stalls, branch accuracy, cache hit rates, AMAT
  |
  +--> Design Explorer & Benchmarks (design_explorer.py, benchmark_l3.py)
         SRAM physical area modeling (kGE) & Pareto frontier generation
```

---

### Instruction Set Architecture (ISA)

The architecture defines a clean 31-opcode RISC-style instruction set operating on 64-bit general-purpose registers:

- **Registers**: `R0` through `R30` are 64-bit general-purpose registers. `R31` is aliased as the Stack Pointer (`SP`), initialised with an isolated 512-byte stack frame per core (`4096 + core_id * 512`) to prevent data collisions during multi-core execution.
- **Flags**: Zero Flag (`ZF`) and Sign Flag (`SF`), updated by `CMP` and `CMPI`.
- **Word Size**: Instructions are packed into fixed 32-bit unsigned integers; arithmetic operations operate over 64-bit values with unsigned modulo wrapping.

| Class | Mnemonics | Description |
|---|---|---|
| Register / Move | `LOAD Rd, imm`<br>`MOV Rd, Rs` | Load immediate integer into register; copy register contents |
| Integer Arithmetic | `ADD Rd, Rs1, Rs2`<br>`SUB Rd, Rs1, Rs2`<br>`MUL Rd, Rs1, Rs2`<br>`DIV Rd, Rs1, Rs2` | 64-bit arithmetic with division-by-zero protection (returns 0) |
| Immediate Arithmetic | `ADDI Rd, Rs1, imm`<br>`SHL Rd, Rs1, imm`<br>`SHR Rd, Rs1, imm` | Immediate addition, logical left shift, and logical right shift |
| Bitwise Logic | `AND Rd, Rs1, Rs2`<br>`OR Rd, Rs1, Rs2`<br>`XOR Rd, Rs1, Rs2` | Bitwise conjunction, disjunction, and exclusive-or |
| Memory Indirect | `LD Rd, Rs`<br>`ST Rd, Rs` | Load word from `mem[Rs]` into `Rd`; store word `Rs` into `mem[Rd]` |
| Memory Absolute | `LDI Rd, addr`<br>`STI addr, Rs` | Direct addressing load from and store to absolute memory locations |
| Stack Operations | `PUSH Rs`<br>`POP Rd` | Decrement `SP` by 8 and store; read from `mem[SP]` and increment `SP` |
| Subroutines | `CALL target`<br>`RET` | Push return address (`PC + 1`) to stack and jump; pop target address from stack and return |
| Comparisons | `CMP Rs1, Rs2`<br>`CMPI Rs1, imm` | Compare operands and set condition flags: `ZF = (op1 == op2)`, `SF = (op1 < op2)` |
| Conditional Branches | `JE target`<br>`JNE target`<br>`JL target`<br>`JGE target` | Branch if equal (`ZF == 1`), not equal (`ZF == 0`), less (`SF == 1`), greater or equal (`SF == 0`) |
| Unconditional Branches | `JMP target`<br>`JNZ Rs, target` | Unconditional jump to target address; jump if `Rs != 0` |
| Control & Debug | `PRINT Rs`<br>`NOP`<br>`HALT` | Record register value to core output stream; cycle no-op; terminate core execution |

---

### Instruction Encoding (32-bit)

Instructions use fixed-width 32-bit fields packed and decoded via bitmasks in `assembler.py`:

```
R-Type    [31:26 opcode] [25:21 rd] [20:16 rs1] [15:11 rs2] [10:0 unused]
I-Type    [31:26 opcode] [25:21 rd] [20:16 rs1] [15:0 imm16 (sign-extended)]
J-Type    [31:26 opcode] [20:0 target21]
JNZ-Type  [31:26 opcode] [20:16 rs1] [15:0 target16]
```

Immediate values in I-type formats are sign-extended from 16 bits to 64 bits upon decoding.

---

### 5-Stage In-Order Pipeline

The in-order core (`cpu_core.py`) models classic RISC instruction flow across five synchronous stages:

```
[ IF ] ---> (IF/ID) ---> [ ID ] ---> (ID/EX) ---> [ EX ] ---> (EX/MEM) ---> [ MEM ] ---> (MEM/WB) ---> [ WB ]
```

Each stage reads from its inbound pipeline register and computes the values for the next register. At the end of `Core.step()`, all pipeline registers update simultaneously to represent a single clock edge.

#### Hazard Handling and Bypassing

- **ALU Data Hazards (RAW)**: Full forwarding logic checks destinations in `EX/MEM` and `MEM/WB` against source registers `rs1` and `rs2` in the `ID/EX` latch. When a dependency is detected, values are bypassed directly into ALU inputs, eliminating stalls.
- **Load-Use Hazards**: If an instruction in `ID` depends on a destination loaded by a memory read instruction currently in `EX` (`id_ex.is_mem_read`), bypassing is impossible because the memory value is not yet available. The hazard unit handles this by:
  1. Freezing the `IF/ID` pipeline register.
  2. Freezing the program counter (`self.pc`).
  3. Inserting a bubble (`None`) into `id_ex`.
  This introduces exactly one stall cycle, after which the loaded value is forwarded from `MEM/WB`.
- **Control Hazards**: Handled via the branch prediction unit. If a branch misprediction is detected upon execution in `EX`, both `IF/ID` and `ID/EX` registers are flushed (a 2-cycle branch penalty), and the PC redirects to the resolved address.

---

### Branch Prediction Unit

To mitigate branch penalties on loop-heavy workloads, `cpu_core.py` incorporates a dynamic **2-bit saturating counter branch predictor** coupled with a **Branch Target Buffer (BTB)**:

- **State Machine**: 
  - `00`: Strongly Not Taken
  - `01`: Weakly Not Taken
  - `10`: Weakly Taken
  - `11`: Strongly Taken
- **BTB**: 64-entry cache mapping branch instruction PCs to predicted target addresses.
- **Operation**:
  - In `IF`, the branch instruction index indexes into the Pattern History Table (PHT). If the counter state is `>= 2` and the target is cached in the BTB, execution speculatively redirects to the target.
  - In `EX`, the actual branch outcome is evaluated. The 2-bit counter saturates toward the outcome, and the BTB updates with the observed target. On misprediction, pipeline registers are flushed and the correct target is loaded.
- **Impact**: Reduces taken-loop branch penalties from 2 cycles per iteration to 0 cycles during steady-state loop execution, yielding ~90% accuracy on structured iterative benchmarks.

---

### Out-of-Order Execution Engine (Tomasulo + ROB)

The `ooo_core.py` module provides an alternative execution engine implementing dynamic scheduling via Tomasulo's algorithm with a Reorder Buffer for precise interrupts and in-order retirement:

```
                      +-------------------+
                      | Instruction Fetch |
                      +---------+---------+
                                |
                      +---------v---------+
                      | In-Order Dispatch | <---> Register Alias Table (RAT)
                      +----+---------+----+
                           |         |
              +------------+         +------------+
              |                                   |
    +---------v----------+             +----------v---------+
    | Reservation        |             | Circular           |
    | Stations (RS)      |             | Reorder Buffer     |
    | ALU (4) / MEM (4)  |             | (ROB - 16 entries) |
    +---------+----------+             +----------+---------+
              |                                   |
    +---------v----------+                        |
    | Execution Units    |                        |
    | Out-of-Order Issue |                        |
    +---------+----------+                        |
              |                                   |
    +---------v-----------------------------------v---------+
    | Common Data Bus (CDB) Result Broadcast                |
    +-----------------------------+-------------------------+
                                  |
                      +-----------v-----------+
                      | In-Order Retirement   | ---> Architectural
                      | & Store Commit        |      Register File (ARF)
                      +-----------------------+
```

1. **In-Order Dispatch & Register Renaming**:
   - The Register Alias Table (RAT) maps each architectural register (`R0`–`R31`) to the in-flight ROB tag producing its next value.
   - Dispatch renames register operands to ROB tags, completely eliminating Write-After-Write (WAW) and Write-After-Read (WAR) hazards.
2. **Reservation Stations**:
   - 4 ALU stations, 4 Memory stations, and 2 Branch stations.
   - Instructions wait in reservation stations until all dependent operand tags are resolved on the Common Data Bus.
3. **Out-of-Order Execution**:
   - Once all operands are ready, execution begins independently of program order. Multi-cycle operations fire as functional units become free.
4. **Common Data Bus (CDB)**:
   - When an operation completes, its ROB tag and computed result broadcast across all reservation stations and the ROB. Waiting stations capture the broadcast value.
5. **Precise In-Order Retirement (ROB)**:
   - A 16-slot circular Reorder Buffer ensures instructions commit to the Architectural Register File (ARF) strictly in program order.
   - Memory store instructions update the cache and main memory only at the head of the ROB upon retirement, preventing speculative memory corruption.
   - Store-to-load forwarding allows speculative loads to read uncommitted store values when addresses match.

---

### Cache Hierarchy and 5 Flow Topologies

The memory subsystem (`cache.py`) implements a three-level hierarchy using set-associative caches with write-through policy:

- **L1 Cache**: 1 KB, 2-way set-associative, 16-byte line size, 1-cycle hit latency (private per core).
- **L2 Cache**: 4 KB, 4-way set-associative, 16-byte line size, 10-cycle hit latency (shared).
- **L3 Cache**: 16 KB, 8-way set-associative, 16-byte line size, 20-cycle hit latency (shared).
- **Main Memory**: 64 KB address space, 50-cycle miss penalty.

The simulator provides five selectable topological lookup flows via `--cache-mode`:

```
Mode 1: L1 ---> L2 ---> Main Memory (Sequential 2-level)

Mode 2: L1 ---> L2 ---> L3 ---> Main Memory (Sequential 3-level)

Mode 3: L1 ---+---> L2 ---+---> Main Memory (Parallel L2 & L3)
              +---> L3 ---+

Mode 4: +---> L1 ---+
        +---> L3 ---+---> L2 ---> Main Memory (Parallel L1 & L3 into L2)

Mode 5: +---> L1 ---+
        +---> L2 ---+---> Main Memory (All Caches in Parallel)
        +---> L3 ---+
```

| Mode | Topology | Operational Behavior |
|---|---|---|
| **1** | `L1 -> L2 -> Mem` | Standard sequential two-level cache. L1 miss accesses L2; L2 miss accesses main memory. |
| **2** | `L1 -> L2 -> L3 -> Mem` | Traditional sequential three-level hierarchy with progressive latency filtering. |
| **3** | `L1 -> (L2 \|\| L3) -> Mem` | On L1 miss, L2 and L3 banks are probed simultaneously, trading bus power for lower miss latency. |
| **4** | `(L1 \|\| L3) -> L2 -> Mem` | Core probes L1 and L3 concurrently; on double miss, falls back to L2 and memory. |
| **5** | `(L1 \|\| L2 \|\| L3) -> Mem` | Full parallel broadcast probing L1, L2, and L3 concurrently; if all miss, fetches from main memory. |

Average Memory Access Time (AMAT) is tracked both empirically (`total_read_latency / total_reads`) and analytically:

$$\text{AMAT} = t_{\text{L1}} + m_{\text{L1}} \times (t_{\text{L2}} + m_{\text{L2}} \times (t_{\text{L3}} + m_{\text{L3}} \times t_{\text{mem}}))$$

---

### Scheduler Concurrency Models

Multi-core execution (`scheduler.py`) supports two distinct operational modes:

1. **Threaded (`--mode threaded`)**:
   - Each of the 10 cores runs on a `threading.Thread`.
   - Cores physically share cache instances (`shared_l2`, `shared_l3`) and memory dictionaries in process space.
   - Execution is subject to Python's Global Interpreter Lock (GIL), simulating concurrent execution interleaved by thread switches.
2. **Multiprocess (`--mode multiprocess`)**:
   - Each core runs inside an independent OS process via `multiprocessing.Process`.
   - Bypasses the GIL, achieving true parallelism across host CPU cores.
   - Core metrics and memory traffic are serialized back to the parent coordinator over an inter-process `Queue`.

---

## Design Space Exploration and Pareto Frontier

The module `design_explorer.py` automates multi-dimensional hardware design sweeps across L1, L2, and L3 cache configurations.

### Physical Silicon Area Cost Model

To evaluate area versus performance trade-offs, the explorer computes cache silicon footprint in **kilo-Gate Equivalents (kGE)** using an analytical SRAM bit-cell and tag array model:

- **Sets per cache**:

$$\text{Sets} = \max\left(1, \frac{\text{Size}}{\text{LineSize} \times \text{Associativity}}\right)$$

- **Tag bits per block**:

$$\text{TagBits} = \text{AddrBits} - \lceil\log_2(\text{Sets})\rceil - \lceil\log_2(\text{LineSize})\rceil + 2 \quad (\text{valid} + \text{dirty})$$

- **Data bits per block**: $\text{LineSize} \times 8 = 128 \text{ bits}$
- **Associativity overhead**: Comparator and multiplexer routing scales with $\left(1 + 0.08 \times \log_2(\text{Assoc})\right)$
- **Total system area**:

$$\text{Area} = \frac{1.5 \times \text{TotalBits} \times \text{AssocOverhead}}{1000} \quad (\text{assuming } 1 \text{ SRAM cell} \approx 1.5 \text{ Gate Equivalents})$$

$$\text{System Area} = (10 \times \text{Area}_{\text{L1}}) + \text{Area}_{\text{L2}} + \text{Area}_{\text{L3}}$$

### Pareto Optimal Results

Sweeping 36 cache configurations across capacity (L1: 512B–2KB, L2: 2KB–8KB, L3: 8KB–32KB) reveals a non-convex Pareto frontier isolating two sweet spots:

| Design Point | L1 Config | L2 Config | L3 Config | Silicon Area | AMAT | Aggregate CPI | Characteristic |
|---|---|---|---|---|---|---|---|
| **Design #1** | 512 B, 2-way | 2 KB, 2-way | 8 KB, 4-way | **289.98 kGE** | 2.1523 cyc | 1.4172 | **Minimum Silicon Area** |
| **Design #2** | 512 B, 2-way | 2 KB, 2-way | 16 KB, 8-way | **392.98 kGE** | 2.1444 cyc | 1.4168 | **Optimal Low Latency** |

Scaling L3 beyond 16 KB in this workload introduces diminishing returns: silicon area expands by >120 kGE for less than a 0.005-cycle improvement in AMAT.

---

## Project Structure

```
pipelined-cpu-sim/
├── config.json                 # Hardware architectural parameters (latencies, sizes)
├── assembler.py                # 2-pass assembler and 32-bit bitmask pack/decode helpers
├── cpu_core.py                 # 5-stage in-order pipeline, hazard detection, forwarding, 2-bit BTB
├── ooo_core.py                 # Tomasulo out-of-order execution core (ROB, RAT, RS, CDB)
├── cache.py                    # Multi-mode cache hierarchy (5 topological flow modes)
├── scheduler.py                # Threaded and Multiprocessing multi-core schedulers
├── demo_programs.py            # Heterogeneous benchmark generator (Fibonacci, Sort, String Reverse)
├── performance.py              # Metrics collector (CPI, stalls, branch accuracy, AMAT)
├── design_explorer.py          # 36-point SRAM area model sweep and Pareto frontier generator
├── benchmark_l3.py             # L3 cache sensitivity benchmarker across capacity and associativity
├── test_suite.py               # 15-test regression verification suite
├── main.py                     # Primary CLI entry point
├── cache_design_space.csv      # Tabular output of all 36 evaluated cache configurations
├── cache_design_pareto.html    # Interactive SVG Pareto frontier chart
├── hpc_architecture_diagram.html # Interactive system micro-architecture schematic
├── reports/                    # Academic conference papers & research documentation
│   ├── final_report.pdf        # Compiled conference paper
│   ├── final_report.tex        # Springer LNCS paper source
│   ├── ieee_report.tex         # IEEE Transactions formatted paper source
│   └── springer_report_draft.tex
└── LICENSE                     # MIT License
```

---

## Getting Started

### Requirements

- **Python 3.10+** (uses modern typing and structural pattern matching features).
- No external Python libraries or third-party packages are required.

```bash
python3 --version
```

### Quickstart

Clone the repository and run the default demo (10 cores, 5-stage in-order pipeline, sequential Mode 1 cache):

```bash
git clone https://github.com/sabhyatadas/pipelined_cpu_sim.git
cd pipelined_cpu_sim

# Run default in-order pipeline demo
python3 main.py
```

### Running the Regression Test Suite

Execute all 15 automated unit and regression tests:

```bash
python3 test_suite.py
# or
python3 main.py --test
```

Expected output:
```
[PASS] basic ALU
[PASS] memory LD/ST (stalls=2)
[PASS] stack + subroutines
[PASS] flags + signed branch JL
[PASS] ALU forwarding (stalls=0)
[PASS] load-use stall (stalls=1)
[PASS] realistic CPI (1.040 over 201 instrs)
[PASS] 2-bit branch predictor accuracy (89.5%)
[PASS] Cache Mode 1 (L1->L2->Mem, AMAT=21.00 cycles)
[PASS] Cache Mode 2 (L1->L2->L3->Mem, AMAT=27.67 cycles)
[PASS] Cache Mode 3 (L1->[L2||L3]->Mem, AMAT=24.33 cycles)
[PASS] Cache Mode 4 ([L1||L3]->L2->Mem, AMAT=27.33 cycles)
[PASS] Cache Mode 5 ([L1||L2||L3]->Mem, AMAT=24.00 cycles)
[PASS] OoO reordering (ooo_issues=3)
[PASS] OoO store-to-load forwarding

15/15 tests passed
```

### CLI Flags Reference

```bash
# Execution Engine Selection
python3 main.py --engine inorder          # 5-stage in-order pipeline (default)
python3 main.py --engine ooo              # Tomasulo out-of-order execution core with ROB

# Branch Prediction Toggle
python3 main.py --no-branch-predictor     # Disable 2-bit predictor (flushes on every taken branch)

# Cache Flow Topologies (Modes 1 to 5)
python3 main.py --cache-mode 1            # Sequential 2-level: L1 -> L2 -> Mem
python3 main.py --cache-mode 2            # Sequential 3-level: L1 -> L2 -> L3 -> Mem
python3 main.py --cache-mode 3            # Parallel L2/L3: L1 -> (L2 || L3) -> Mem
python3 main.py --cache-mode 4            # Parallel L1/L3: (L1 || L3) -> L2 -> Mem
python3 main.py --cache-mode 5            # All Parallel: (L1 || L2 || L3) -> Mem

# Scheduler Concurrency Mode
python3 main.py --mode threaded           # Python threading with shared memory
python3 main.py --mode multiprocess       # OS multiprocessing (bypasses GIL)

# Sensitivity Benchmarks & Design Space Exploration
python3 main.py --benchmark-l3            # Run L3 capacity & associativity sweeps
python3 main.py --explore-cache           # Run 36-point Pareto frontier cache explorer
```

### Hardware Configuration

All hardware parameters are configurable via `config.json`:

```json
{
  "num_cores": 10,
  "register_bits": 64,
  "num_registers": 32,
  "cache_size": 1024,
  "cache_line_size": 16,
  "cache_associativity": 2,
  "l1_hit_time": 1,
  "l2_size": 4096,
  "l2_line_size": 16,
  "l2_associativity": 4,
  "l2_hit_time": 10,
  "l3_size": 16384,
  "l3_line_size": 16,
  "l3_associativity": 8,
  "l3_hit_time": 20,
  "mem_penalty": 50,
  "memory_size": 65536,
  "pipeline_stages": 5,
  "max_cycles": 50000,
  "scheduler_mode": "threaded",
  "cache_mode": 1,
  "branch_predictor": true
}
```

---

## Workload Benchmarks

During multi-core execution, three benchmark programs are assembled and distributed across the 10 cores (`core_id % 3`):

1. **Recursive Fibonacci (`core_id % 3 == 0`)**:
   - Computes `fib(n)` recursively via deep call stacks.
   - Heavily stresses subroutine mechanics (`CALL`, `RET`), stack pointer updates (`PUSH`, `POP`), comparisons (`CMPI`), and branch resolution.
2. **In-Memory Bubble Sort (`core_id % 3 == 1`)**:
   - Sorts 4 words in memory using outer and inner comparison loops.
   - Generates high memory bus traffic, exercising `LDI`, `STI`, and load-use hazard stall handling.
3. **Stack-Based String Reversal (`core_id % 3 == 2`)**:
   - Pushes ASCII byte sequences onto the core stack and pops them back in reverse order.
   - Exercises pipeline forwarding paths and consecutive memory-to-ALU dependencies.

---

## Sample Execution Outputs

### In-Order 5-Stage Pipeline (`--engine inorder`)

```
>>> Starting 10-core 64-bit CPU simulator <<<
    Engine     : INORDER (5-Stage Pipeline)
    Scheduler  : threaded
    Cache Flow : Mode [1] L1 -> L2 -> Main Memory (Sequential 2-Level)
    Branch Pred: 2-bit Saturating Counter + BTB

Core  0 output: [5]
Core  1 output: [8, 28, 30, 49]
Core  2 output: [35, 82, 77, 67]
...
Core  9 output: [5]

====================================================================
  HIGH-PERFORMANCE CPU SIMULATOR - ARCHITECTURE REPORT
====================================================================
  Critical-path cycles  : 205
  Total instructions    : 897
  Aggregate CPI         : 1.4181
  Pipeline Stalls       : 103
  Branch Flushes        : 116
  Branch Predictor (2-bit): Accuracy=56.06% (Hits=148, Mispredicts=116)
--------------------------------------------------------------------
  CACHE HIERARCHY & AMAT METRICS:
  Flow Mode [1]: L1 -> L2 -> Main Memory (Sequential 2-Level)
    L1 ---> L2 ---> Main Memory
  L1 Cache (Private)    : Hits=1358  Misses=123   Hit Rate=91.69%
  L2 Cache (Shared)     : Hits=246   Misses=50    Hit Rate=83.11%
  AMAT                  : 2.0024 cycles
--------------------------------------------------------------------
  Per-core breakdown (sorted by instructions):
    Core  0 | cycles=  205 | instr=  146 | CPI=1.4041 | stalls= 7 | flushes=24
    Core  1 | cycles=  103 | instr=   74 | CPI=1.3919 | stalls=13 | flushes= 6
    Core  2 | cycles=   49 | instr=   33 | CPI=1.4848 | stalls=12 | flushes= 0
====================================================================
```

### Out-of-Order Execution Core (`--engine ooo`)

```
>>> Starting 10-core 64-bit CPU simulator <<<
    Engine     : OOO (Tomasulo OoO + ROB)
    Scheduler  : threaded
    Cache Flow : Mode [1] L1 -> L2 -> Main Memory (Sequential 2-Level)

====================================================================
  HIGH-PERFORMANCE CPU SIMULATOR - ARCHITECTURE REPORT
====================================================================
  Critical-path cycles  : 193
  Total instructions    : 897
  Aggregate CPI         : 1.3946
  Pipeline Stalls       : 78
  Branch Flushes        : 54
--------------------------------------------------------------------
  CACHE HIERARCHY & AMAT METRICS:
  L1 Cache (Private)    : Hits=1470  Misses=127   Hit Rate=92.05%
  L2 Cache (Shared)     : Hits=262   Misses=54    Hit Rate=82.91%
  AMAT                  : 1.9318 cycles
====================================================================
```

Notice that dynamic out-of-order scheduling achieves higher functional unit utilization, reducing critical-path cycles from 205 to 193 and aggregate CPI from 1.4181 to 1.3946 on the same workload mix.

---

## Verification Coverage

The automated test suite in `test_suite.py` exercises every critical corner case of the micro-architecture:

1. `test_basic_alu`: Arithmetic and immediate operation correctness.
2. `test_memory_ld_st`: Direct and indirect load/store sequences and hazard detection.
3. `test_stack_and_subroutines`: Subroutine stack frames (`CALL`/`RET`), SP tracking.
4. `test_flags_and_branches`: Flag setting (`ZF`/`SF`) and signed conditional branching (`JL`/`JE`).
5. `test_forwarding_removes_alu_stall`: Confirms RAW back-to-back ALU instructions complete with 0 stalls.
6. `test_load_use_stalls_exactly_once`: Confirms load-to-use RAW dependencies inject exactly one bubble.
7. `test_pipeline_cpi_is_realistic`: Asserts CPI falls within the realistic physical bounds `(1.0, 2.0)` over 200+ instructions.
8. `test_branch_predictor_accuracy`: Verifies 2-bit bimodal predictor achieves `>= 80%` accuracy on loop branches.
9. `test_cache_mode_1_sequential_l1_l2`: Two-level sequential memory routing verification.
10. `test_cache_mode_2_sequential_l1_l2_l3`: Three-level sequential hierarchy routing verification.
11. `test_cache_mode_3_parallel_l2_l3`: Concurrent L2 and L3 probe verification.
12. `test_cache_mode_4_parallel_l1_l3`: Concurrent L1 and L3 probe verification.
13. `test_cache_mode_5_all_parallel`: Concurrent three-level broadcast verification.
14. `test_ooo_arithmetic_and_reordering`: Validates Tomasulo out-of-order instruction issue with arithmetic reordering.
15. `test_ooo_store_to_load_forwarding`: Verifies uncommitted store buffer forwarding to dependent loads.

---

## Technical Reports

The `reports/` directory contains academic conference paper drafts detailing the simulator's theoretical formulation, evaluation methodology, and architectural findings:

- `reports/final_report.pdf`: Complete compiled academic report with performance plots and system diagrams.
- `reports/ieee_report.tex`: IEEE Transactions on Computer Architecture submission draft.
- `reports/springer_report_draft.tex`: Springer LNCS (Lecture Notes in Computer Science) proceedings draft.

---

## Roadmap

### Pipeline and ISA
- [x] Dynamic 2-bit saturating counter branch predictor with BTB
- [x] Out-of-order execution engine (Tomasulo algorithm, ROB, RAT, RS, CDB)
- [ ] ELF binary loader to execute compiled binaries without source assembly
- [ ] Interactive step-through web visualizer for instruction latch inspection

### Cache and Memory Systems
- [x] Shared L3 cache bank with 5 configurable topology modes
- [x] L3 sensitivity benchmarker across capacity and associativity
- [x] Cache hierarchy design space explorer with SRAM area model (kGE) and Pareto frontier extraction
- [ ] Multi-core cache coherence protocol (MESI/MOESI) with bus snooping

### Accelerators and Concurrency
- [ ] Systolic array matrix multiplication coprocessor (weight-stationary dataflow)
- [ ] SIMT GPU warp scheduler model with thread divergence handling
- [ ] Reinforcement learning cache arbitration policy for skewed multicore workloads

---

## License

This project is open-source and released under the [MIT License](LICENSE).
