"""
Multi-Mode Cache Hierarchy with Latency Simulation and AMAT Tracking.
Supports 5 configurable topological cache flows:
  Mode 1: L1 -> L2 -> Main Memory (Sequential 2-Level)
  Mode 2: L1 -> L2 -> L3 -> Main Memory (Sequential 3-Level)
  Mode 3: L1 -> (L2 || L3) -> Main Memory (Parallel L2 and L3)
  Mode 4: (L1 || L3) -> L2 -> Main Memory (Parallel L1 and L3 to L2)
  Mode 5: (L1 || L2 || L3) -> Main Memory (All Caches in Parallel)
"""

import json

with open("config.json") as f:
    CFG = json.load(f)

CACHE_MODES = {
    1: "L1 -> L2 -> Main Memory (Sequential 2-Level)",
    2: "L1 -> L2 -> L3 -> Main Memory (Sequential 3-Level)",
    3: "L1 -> (L2 || L3) -> Main Memory (Parallel L2 and L3)",
    4: "(L1 || L3) -> L2 -> Main Memory (Parallel L1 and L3 to L2)",
    5: "(L1 || L2 || L3) -> Main Memory (All Caches in Parallel)",
}

CACHE_DIAGRAMS = {
    1: "L1 ──▶ L2 ──▶ Main Memory",
    2: "L1 ──▶ L2 ──▶ L3 ──▶ Main Memory",
    3: "L1 ──┬──▶ L2 ──┬──▶ Main Memory\n       └──▶ L3 ──┘",
    4: "┌──▶ L1 ──┐\n└──▶ L3 ──┴──▶ L2 ──▶ Main Memory",
    5: "┌──▶ L1 ──┐\n├──▶ L2 ──┼──▶ Main Memory\n└──▶ L3 ──┘",
}


def normalize_cache_mode(mode):
    """Normalize input integer, string, or alias to an integer 1..5."""
    if mode is None:
        return 1
    if isinstance(mode, int):
        if mode in (1, 2, 3, 4, 5):
            return mode
        raise ValueError(f"Invalid cache mode: {mode}. Must be 1, 2, 3, 4, or 5.")
    mode_str = str(mode).strip().lower()
    mapping = {
        "1": 1,
        "seq2": 1,
        "l1_l2_seq": 1,
        "2": 2,
        "seq3": 2,
        "l1_l2_l3_seq": 2,
        "3": 3,
        "parallel_l2_l3": 3,
        "l1_to_parallel_l2_l3": 3,
        "4": 4,
        "parallel_l1_l3": 4,
        "parallel_l1_l3_to_l2": 4,
        "5": 5,
        "all_parallel": 5,
        "parallel_l1_l2_l3": 5,
    }
    if mode_str in mapping:
        return mapping[mode_str]
    raise ValueError(
        f"Invalid cache mode '{mode}'. Choose 1, 2, 3, 4, 5, or aliases "
        "('seq2', 'seq3', 'parallel_l2_l3', 'parallel_l1_l3', 'all_parallel')."
    )


class CacheLine:
    def __init__(self, line_size):
        self.valid = False
        self.tag = 0
        self.data = [0] * line_size


class BaseCache:
    def __init__(self, size, line_size, associativity, hit_time=1):
        self.size = size
        self.line_size = line_size
        self.assoc = associativity
        self.hit_time = hit_time
        self.num_sets = max(1, size // (line_size * associativity))
        self.sets = [
            [CacheLine(line_size) for _ in range(self.assoc)]
            for _ in range(self.num_sets)
        ]
        self.hits = 0
        self.misses = 0

    def _decode(self, addr):
        offset = addr % self.line_size
        set_index = (addr // self.line_size) % self.num_sets
        tag = addr // (self.line_size * self.num_sets)
        return set_index, tag, offset

    def probe(self, addr):
        set_index, tag, offset = self._decode(addr)
        target_set = self.sets[set_index]
        for line in target_set:
            if line.valid and line.tag == tag:
                return True, line, offset
        return False, None, offset

    def insert(self, addr, block_data=None):
        set_index, tag, offset = self._decode(addr)
        target_set = self.sets[set_index]
        victim = target_set[0]
        for line in target_set:
            if not line.valid:
                victim = line
                break
        victim.valid = True
        victim.tag = tag
        if block_data is not None:
            victim.data = list(block_data)
        return victim, offset

    @property
    def hit_rate(self):
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    @property
    def miss_rate(self):
        total = self.hits + self.misses
        return self.misses / total if total else 0.0


class MemoryHierarchy:
    """Configurable cache hierarchy supporting 5 topological flows."""

    def __init__(
        self,
        main_memory=None,
        l2_cache=None,
        l3_cache=None,
        cfg=None,
        mode=None,
    ):
        self.cfg = cfg or CFG
        raw_mode = mode if mode is not None else self.cfg.get("cache_mode", 1)
        self.mode = normalize_cache_mode(raw_mode)
        self.mode_name = CACHE_MODES[self.mode]
        self.mode_diagram = CACHE_DIAGRAMS[self.mode]

        self.main_memory = main_memory if main_memory is not None else {}

        self.l1_hit_time = self.cfg.get("l1_hit_time", 1)
        self.l2_hit_time = self.cfg.get("l2_hit_time", 10)
        self.l3_hit_time = self.cfg.get("l3_hit_time", 20)
        self.mem_penalty = self.cfg.get("mem_penalty", 50)

        # Private L1 cache
        l1_size = self.cfg.get("cache_size", 1024)
        l1_line = self.cfg.get("cache_line_size", 16)
        l1_assoc = self.cfg.get("cache_associativity", 2)
        self.l1 = BaseCache(l1_size, l1_line, l1_assoc, hit_time=self.l1_hit_time)

        # Shared L2 cache
        if l2_cache is not None:
            self.l2 = l2_cache
        else:
            l2_size = self.cfg.get("l2_size", 4096)
            l2_line = self.cfg.get("l2_line_size", 16)
            l2_assoc = self.cfg.get("l2_associativity", 4)
            self.l2 = BaseCache(l2_size, l2_line, l2_assoc, hit_time=self.l2_hit_time)

        # Shared L3 cache
        if l3_cache is not None:
            self.l3 = l3_cache
        else:
            l3_size = self.cfg.get("l3_size", 16384)
            l3_line = self.cfg.get("l3_line_size", 16)
            l3_assoc = self.cfg.get("l3_associativity", 8)
            self.l3 = BaseCache(l3_size, l3_line, l3_assoc, hit_time=self.l3_hit_time)

        # Latency tracking for empirical AMAT
        self.total_read_latency = 0
        self.total_reads = 0

    def read(self, addr):
        """Read from memory through configured cache flow topology.
        Returns (value, latency).
        """
        if self.mode == 1:
            val, latency = self._read_mode_1(addr)
        elif self.mode == 2:
            val, latency = self._read_mode_2(addr)
        elif self.mode == 3:
            val, latency = self._read_mode_3(addr)
        elif self.mode == 4:
            val, latency = self._read_mode_4(addr)
        elif self.mode == 5:
            val, latency = self._read_mode_5(addr)
        else:
            val, latency = self._read_mode_1(addr)

        self.total_read_latency += latency
        self.total_reads += 1
        return val, latency

    def _read_mode_1(self, addr):
        """Mode 1: L1 -> L2 -> Main Memory (Sequential 2-level)."""
        # 1. L1 lookup
        hit1, line1, off1 = self.l1.probe(addr)
        if hit1:
            self.l1.hits += 1
            return line1.data[off1], self.l1_hit_time

        # L1 Miss -> L2 lookup
        self.l1.misses += 1
        hit2, line2, off2 = self.l2.probe(addr)
        if hit2:
            self.l2.hits += 1
            val = line2.data[off2]
            self.l1.insert(addr, line2.data)
            return val, self.l1_hit_time + self.l2_hit_time

        # L2 Miss -> Main Memory fetch
        self.l2.misses += 1
        val = self.main_memory.get(addr, 0)
        block = [0] * self.l1.line_size
        block[off1] = val
        self.l2.insert(addr, block)
        self.l1.insert(addr, block)
        return val, self.l1_hit_time + self.l2_hit_time + self.mem_penalty

    def _read_mode_2(self, addr):
        """Mode 2: L1 -> L2 -> L3 -> Main Memory (Sequential 3-level)."""
        # 1. L1 lookup
        hit1, line1, off1 = self.l1.probe(addr)
        if hit1:
            self.l1.hits += 1
            return line1.data[off1], self.l1_hit_time

        # L1 Miss -> L2 lookup
        self.l1.misses += 1
        hit2, line2, off2 = self.l2.probe(addr)
        if hit2:
            self.l2.hits += 1
            val = line2.data[off2]
            self.l1.insert(addr, line2.data)
            return val, self.l1_hit_time + self.l2_hit_time

        # L2 Miss -> L3 lookup
        self.l2.misses += 1
        hit3, line3, off3 = self.l3.probe(addr)
        if hit3:
            self.l3.hits += 1
            val = line3.data[off3]
            self.l2.insert(addr, line3.data)
            self.l1.insert(addr, line3.data)
            return val, self.l1_hit_time + self.l2_hit_time + self.l3_hit_time

        # L3 Miss -> Main Memory fetch
        self.l3.misses += 1
        val = self.main_memory.get(addr, 0)
        block = [0] * self.l1.line_size
        block[off1] = val
        self.l3.insert(addr, block)
        self.l2.insert(addr, block)
        self.l1.insert(addr, block)
        return (
            val,
            self.l1_hit_time + self.l2_hit_time + self.l3_hit_time + self.mem_penalty,
        )

    def _read_mode_3(self, addr):
        """Mode 3: L1 -> (L2 || L3) -> Main Memory.
        L1 leads to L2/L3 in parallel; L2/L3 connect to main memory.
        """
        # 1. L1 lookup
        hit1, line1, off1 = self.l1.probe(addr)
        if hit1:
            self.l1.hits += 1
            return line1.data[off1], self.l1_hit_time

        # L1 Miss -> L2 and L3 probed in parallel
        self.l1.misses += 1
        hit2, line2, off2 = self.l2.probe(addr)
        hit3, line3, off3 = self.l3.probe(addr)

        if hit2 and hit3:
            self.l2.hits += 1
            self.l3.hits += 1
            latency = self.l1_hit_time + min(self.l2_hit_time, self.l3_hit_time)
            val = line2.data[off2]
            self.l1.insert(addr, line2.data)
            return val, latency

        if hit2 and not hit3:
            self.l2.hits += 1
            self.l3.misses += 1
            val = line2.data[off2]
            self.l1.insert(addr, line2.data)
            self.l3.insert(addr, line2.data)
            latency = self.l1_hit_time + self.l2_hit_time
            return val, latency

        if hit3 and not hit2:
            self.l2.misses += 1
            self.l3.hits += 1
            val = line3.data[off3]
            self.l1.insert(addr, line3.data)
            self.l2.insert(addr, line3.data)
            latency = self.l1_hit_time + self.l3_hit_time
            return val, latency

        # Both L2 and L3 miss -> Main Memory fetch
        self.l2.misses += 1
        self.l3.misses += 1
        val = self.main_memory.get(addr, 0)
        block = [0] * self.l1.line_size
        block[off1] = val
        self.l3.insert(addr, block)
        self.l2.insert(addr, block)
        self.l1.insert(addr, block)
        latency = (
            self.l1_hit_time
            + max(self.l2_hit_time, self.l3_hit_time)
            + self.mem_penalty
        )
        return val, latency

    def _read_mode_4(self, addr):
        """Mode 4: (L1 || L3) -> L2 -> Main Memory.
        L1 and L3 in parallel; both connect to L2; L2 connects to main memory.
        """
        # 1. L1 and L3 probed concurrently as first level
        hit1, line1, off1 = self.l1.probe(addr)
        hit3, line3, off3 = self.l3.probe(addr)

        if hit1 and hit3:
            self.l1.hits += 1
            self.l3.hits += 1
            latency = min(self.l1_hit_time, self.l3_hit_time)
            return line1.data[off1], latency

        if hit1 and not hit3:
            self.l1.hits += 1
            self.l3.misses += 1
            self.l3.insert(addr, line1.data)
            return line1.data[off1], self.l1_hit_time

        if hit3 and not hit1:
            self.l1.misses += 1
            self.l3.hits += 1
            val = line3.data[off3]
            self.l1.insert(addr, line3.data)
            return val, self.l3_hit_time

        # Both L1 and L3 miss
        self.l1.misses += 1
        self.l3.misses += 1
        parallel_t1 = max(self.l1_hit_time, self.l3_hit_time)

        # 2. Both connect to L2
        hit2, line2, off2 = self.l2.probe(addr)
        if hit2:
            self.l2.hits += 1
            val = line2.data[off2]
            self.l1.insert(addr, line2.data)
            self.l3.insert(addr, line2.data)
            latency = parallel_t1 + self.l2_hit_time
            return val, latency

        # 3. L2 miss -> Main memory fetch
        self.l2.misses += 1
        val = self.main_memory.get(addr, 0)
        block = [0] * self.l1.line_size
        block[off1] = val
        self.l2.insert(addr, block)
        self.l3.insert(addr, block)
        self.l1.insert(addr, block)
        latency = parallel_t1 + self.l2_hit_time + self.mem_penalty
        return val, latency

    def _read_mode_5(self, addr):
        """Mode 5: (L1 || L2 || L3) -> Main Memory.
        All three caches in parallel, connected to main memory.
        """
        hit1, line1, off1 = self.l1.probe(addr)
        hit2, line2, off2 = self.l2.probe(addr)
        hit3, line3, off3 = self.l3.probe(addr)

        if hit1:
            # L1 responded fastest
            self.l1.hits += 1
            if hit2:
                self.l2.hits += 1
            else:
                self.l2.misses += 1
                self.l2.insert(addr, line1.data)
            if hit3:
                self.l3.hits += 1
            else:
                self.l3.misses += 1
                self.l3.insert(addr, line1.data)
            return line1.data[off1], self.l1_hit_time

        if hit2:
            # L1 missed, L2 hit
            self.l1.misses += 1
            self.l2.hits += 1
            val = line2.data[off2]
            self.l1.insert(addr, line2.data)
            if hit3:
                self.l3.hits += 1
            else:
                self.l3.misses += 1
                self.l3.insert(addr, line2.data)
            return val, self.l2_hit_time

        if hit3:
            # L1 and L2 missed, L3 hit
            self.l1.misses += 1
            self.l2.misses += 1
            self.l3.hits += 1
            val = line3.data[off3]
            self.l1.insert(addr, line3.data)
            self.l2.insert(addr, line3.data)
            return val, self.l3_hit_time

        # All three missed
        self.l1.misses += 1
        self.l2.misses += 1
        self.l3.misses += 1
        parallel_time = max(self.l1_hit_time, self.l2_hit_time, self.l3_hit_time)
        val = self.main_memory.get(addr, 0)
        block = [0] * self.l1.line_size
        block[off1] = val
        self.l1.insert(addr, block)
        self.l2.insert(addr, block)
        self.l3.insert(addr, block)
        latency = parallel_time + self.mem_penalty
        return val, latency

    def write(self, addr, val):
        """Write-through to main memory and update/allocate in active caches."""
        self.main_memory[addr] = val

        # Always update/allocate in L1
        hit1, line1, off1 = self.l1.probe(addr)
        if hit1:
            self.l1.hits += 1
            line1.data[off1] = val
        else:
            self.l1.misses += 1
            block = [0] * self.l1.line_size
            block[off1] = val
            self.l1.insert(addr, block)

        # Update/allocate in L2
        hit2, line2, off2 = self.l2.probe(addr)
        if hit2:
            self.l2.hits += 1
            line2.data[off2] = val
        else:
            self.l2.misses += 1
            block = [0] * self.l2.line_size
            block[off2] = val
            self.l2.insert(addr, block)

        # Update/allocate in L3 for modes 2, 3, 4, 5
        if self.mode in (2, 3, 4, 5):
            hit3, line3, off3 = self.l3.probe(addr)
            if hit3:
                self.l3.hits += 1
                line3.data[off3] = val
            else:
                self.l3.misses += 1
                block = [0] * self.l3.line_size
                block[off3] = val
                self.l3.insert(addr, block)

    def access(self, addr):
        """Compatibility helper returning value."""
        val, _ = self.read(addr)
        return val

    @property
    def hits(self):
        return self.l1.hits

    @property
    def misses(self):
        return self.l1.misses

    @property
    def hit_rate(self):
        return self.l1.hit_rate

    @property
    def amat(self):
        """Average Memory Access Time in cycles."""
        if self.total_reads > 0:
            return self.total_read_latency / self.total_reads

        # Analytical fallback
        l1_m = self.l1.miss_rate
        l2_m = self.l2.miss_rate
        l3_m = self.l3.miss_rate

        if self.mode == 1:
            return self.l1_hit_time + l1_m * (
                self.l2_hit_time + l2_m * self.mem_penalty
            )
        elif self.mode == 2:
            return self.l1_hit_time + l1_m * (
                self.l2_hit_time + l2_m * (self.l3_hit_time + l3_m * self.mem_penalty)
            )
        elif self.mode == 3:
            return self.l1_hit_time + l1_m * (
                min(self.l2_hit_time, self.l3_hit_time)
                + (l2_m * l3_m) * self.mem_penalty
            )
        elif self.mode == 4:
            return min(self.l1_hit_time, self.l3_hit_time) + (l1_m * l3_m) * (
                self.l2_hit_time + l2_m * self.mem_penalty
            )
        elif self.mode == 5:
            return min(self.l1_hit_time, self.l2_hit_time, self.l3_hit_time) + (
                l1_m * l2_m * l3_m * self.mem_penalty
            )
        return self.l1_hit_time


# Legacy Cache alias for backward compatibility
Cache = MemoryHierarchy
