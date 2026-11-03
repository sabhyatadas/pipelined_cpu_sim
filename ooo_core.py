"""
Out-of-Order Execution Core implementing Tomasulo's Algorithm with a Reorder Buffer (ROB).

Micro-architecture features:
  - In-order Dispatch and Instruction Renaming (eliminates WAW / WAR hazards)
  - Register Alias Table (RAT) tracking in-flight producing ROB entries
  - Reservation Stations (RS) for ALU, Memory, and Branch units
  - Out-of-order Issue & Execution (operands fired as soon as ready on CDB)
  - Common Data Bus (CDB) broadcasting result tags and values
  - Precise In-order Retirement/Commit via circular Reorder Buffer (ROB)
"""

import json
from assembler import decode_instruction

with open("config.json") as f:
    CFG = json.load(f)

REG_BITS = CFG.get("register_bits", 64)
MASK = (1 << REG_BITS) - 1
NUM_REG = CFG.get("num_registers", 32)


def truncate(val):
    return val & MASK


class ROBEntry:
    def __init__(self, rob_id, pc, op, dest_reg=None):
        self.rob_id = rob_id
        self.pc = pc
        self.op = op
        self.dest_reg = dest_reg
        self.value = 0
        self.ready = False
        self.is_store = False
        self.mem_addr = 0
        self.store_val = 0
        self.is_print = False
        self.print_val = 0
        self.is_halt = False
        self.is_branch = False
        self.branch_taken = False
        self.branch_target = 0
        self.sp_delta = 0


class ReservationStation:
    def __init__(self, name, fu_type):
        self.name = name
        self.fu_type = fu_type  # "ALU", "MEM", "BRANCH"
        self.busy = False
        self.rob_id = None
        self.op = None
        self.vj = 0
        self.qj = None  # rob_id producing vj if waiting
        self.vk = 0
        self.qk = None  # rob_id producing vk if waiting
        self.val_rd = 0
        self.q_rd = None  # for ST target address
        self.imm = 0
        self.target = 0
        self.pc = 0
        self.executing = False
        self.cycles_left = 0
        self.result = 0
        self.mem_addr = 0
        self.store_val = 0
        self.spec_sp = 0

    def clear(self):
        self.busy = False
        self.rob_id = None
        self.op = None
        self.vj = 0
        self.qj = None
        self.vk = 0
        self.qk = None
        self.val_rd = 0
        self.q_rd = None
        self.imm = 0
        self.target = 0
        self.pc = 0
        self.executing = False
        self.cycles_left = 0
        self.result = 0
        self.mem_addr = 0
        self.store_val = 0
        self.spec_sp = 0


class OoOCore:
    """Out-of-Order CPU Core with Tomasulo's Algorithm and Reorder Buffer."""

    def __init__(self, core_id, program, memory_hierarchy, rob_size=16):
        self.core_id = core_id
        self.program = program
        self.memory = memory_hierarchy
        self.cache = memory_hierarchy
        self.rob_capacity = rob_size

        self.pc = 0
        self.halted = False
        self.output = []

        # Architectural Register File (ARF)
        self.registers = [0] * NUM_REG
        self.registers[31] = 4096 + (self.core_id * 512)  # SP
        self.zf = 0
        self.sf = 0
        self.last_flag_rob_id = None

        # Register Alias Table (RAT): maps reg_idx -> rob_id or None (in ARF)
        self.rat = [None] * NUM_REG

        # Reorder Buffer (ROB)
        self.rob = []
        self.next_rob_id = 0

        # Reservation Stations
        self.rs_alu = [ReservationStation(f"ALU_{i}", "ALU") for i in range(4)]
        self.rs_mem = [ReservationStation(f"MEM_{i}", "MEM") for i in range(4)]
        self.rs_branch = [
            ReservationStation(f"BR_{i}", "BRANCH") for i in range(2)
        ]
        self.all_rs = self.rs_alu + self.rs_mem + self.rs_branch

        # Performance Counters
        self.cycles = 0
        self.instructions = 0
        self.stalls = 0
        self.flushes = 0
        self.ooo_issues = 0  # Count of instructions issued out-of-order

    @property
    def sp(self):
        return self.registers[31]

    @sp.setter
    def sp(self, val):
        self.registers[31] = truncate(val)

    def _get_operand(self, reg_idx):
        """Lookup an architectural register in RAT and ARF/ROB."""
        rob_id = self.rat[reg_idx]
        if rob_id is None:
            # Value is ready in ARF
            return self.registers[reg_idx], None

        # Value is in flight: check if produced and ready in ROB
        for entry in self.rob:
            if entry.rob_id == rob_id:
                if entry.ready:
                    return entry.value, None
                else:
                    return 0, rob_id
        return self.registers[reg_idx], None

    def _find_free_rs(self, fu_type):
        pool = {
            "ALU": self.rs_alu,
            "MEM": self.rs_mem,
            "BRANCH": self.rs_branch,
        }.get(fu_type, self.rs_alu)
        for rs in pool:
            if not rs.busy:
                return rs
        return None

    def get_speculative_sp(self):
        delta = sum(e.sp_delta for e in self.rob)
        return truncate(self.registers[31] + delta)

    def step(self):
        """Clock the Out-of-Order core by 1 cycle."""
        if self.halted:
            return False

        self.cycles += 1

        # =====================================================================
        # STAGE 1: COMMIT / RETIRE (In-Order from ROB Head)
        # =====================================================================
        if len(self.rob) > 0:
            head = self.rob[0]
            if head.ready:
                # Commit head
                self.rob.pop(0)
                self.instructions += 1

                # Register write-back to ARF
                if head.dest_reg is not None and 0 <= head.dest_reg < NUM_REG:
                    self.registers[head.dest_reg] = truncate(head.value)
                    # Clear RAT if RAT still points to this ROB entry
                    if self.rat[head.dest_reg] == head.rob_id:
                        self.rat[head.dest_reg] = None

                # Stack Pointer Commit
                if head.sp_delta != 0:
                    self.registers[31] = truncate(self.registers[31] + head.sp_delta)

                # Store commit to memory
                if head.is_store:
                    self.memory.write(head.mem_addr, head.store_val)

                # System outputs
                if head.is_print:
                    self.output.append(head.print_val)

                if head.is_halt:
                    self.halted = True
                    return False

                # Conditional Branch recovery if branch was taken
                if (
                    head.is_branch
                    and head.op in ("JNZ", "JE", "JNE", "JL", "JGE")
                    and head.branch_taken
                ):
                    self.pc = head.branch_target
                    self.flushes += 1
                    self.rob.clear()
                    for rs in self.all_rs:
                        rs.clear()
                    self.rat = [None] * NUM_REG

        # =====================================================================
        # STAGE 2: WRITE-BACK / COMMON DATA BUS (CDB) BROADCAST
        # =====================================================================
        cdb_broadcasts = []
        for rs in self.all_rs:
            if rs.busy and rs.executing and rs.cycles_left == 0:
                cdb_broadcasts.append(
                    (
                        rs.rob_id,
                        rs.result,
                        rs.mem_addr,
                        rs.store_val,
                        getattr(rs, "branch_taken", False),
                        getattr(rs, "branch_target", 0),
                    )
                )
                rs.clear()

        for (
            rob_id,
            res,
            mem_addr,
            store_val,
            br_taken,
            br_target,
        ) in cdb_broadcasts:
            # Broadcast to waiting RS entries
            for rs in self.all_rs:
                if rs.busy:
                    if rs.qj == rob_id:
                        rs.vj = res
                        rs.qj = None
                    if rs.qk == rob_id:
                        rs.vk = res
                        rs.qk = None
                    if rs.q_rd == rob_id:
                        rs.val_rd = res
                        rs.q_rd = None

            # Broadcast to ROB entry
            for entry in self.rob:
                if entry.rob_id == rob_id:
                    entry.value = res
                    if entry.is_print:
                        entry.print_val = res
                    entry.mem_addr = mem_addr
                    entry.store_val = store_val
                    entry.branch_taken = br_taken
                    entry.branch_target = br_target
                    entry.ready = True

        # =====================================================================
        # STAGE 3: EXECUTE (Advance functional units)
        # =====================================================================
        for rs in self.all_rs:
            if rs.busy and rs.executing and rs.cycles_left > 0:
                rs.cycles_left -= 1
                if rs.cycles_left == 0:
                    # Compute result based on operation
                    op = rs.op
                    v1 = rs.vj
                    v2 = rs.vk
                    imm = rs.imm

                    if op == "LOAD":
                        rs.result = truncate(imm)
                    elif op == "MOV":
                        rs.result = truncate(v1)
                    elif op == "ADD":
                        rs.result = truncate(v1 + v2)
                    elif op == "ADDI":
                        rs.result = truncate(v1 + imm)
                    elif op == "SUB":
                        rs.result = truncate(v1 - v2)
                    elif op == "MUL":
                        rs.result = truncate(v1 * v2)
                    elif op == "DIV":
                        rs.result = 0 if v2 == 0 else truncate(v1 // v2)
                    elif op == "AND":
                        rs.result = truncate(v1 & v2)
                    elif op == "OR":
                        rs.result = truncate(v1 | v2)
                    elif op == "XOR":
                        rs.result = truncate(v1 ^ v2)
                    elif op == "SHL":
                        rs.result = truncate(v1 << (imm & 63))
                    elif op == "SHR":
                        rs.result = truncate(v1 >> (imm & 63))
                    elif op == "CMP":
                        zf = 1 if v1 == v2 else 0
                        sf = 1 if v1 < v2 else 0
                        self.zf = zf
                        self.sf = sf
                        rs.result = (zf << 1) | sf
                    elif op == "CMPI":
                        zf = 1 if v1 == imm else 0
                        sf = 1 if v1 < imm else 0
                        self.zf = zf
                        self.sf = sf
                        rs.result = (zf << 1) | sf
                    elif op == "PRINT":
                        rs.result = v1
                        rs.store_val = v1
                    elif op in ("LD", "LDI", "POP"):
                        addr = (
                            rs.imm
                            if op == "LDI"
                            else (rs.spec_sp - 8 if op == "POP" else v1)
                        )
                        # Store-to-Load Forwarding: check for earlier in-flight stores in ROB
                        forwarded_val = None
                        waiting_for_store = False

                        for entry in self.rob:
                            if entry.rob_id >= rs.rob_id:
                                break
                            if entry.is_store:
                                if not entry.ready:
                                    # Prior store has not computed address/value yet; wait
                                    waiting_for_store = True
                                    break
                                elif entry.mem_addr == addr:
                                    forwarded_val = entry.store_val

                        if waiting_for_store:
                            # Re-try next cycle
                            rs.cycles_left = 1
                            continue

                        if forwarded_val is not None:
                            val = forwarded_val
                        else:
                            val, _ = self.memory.read(addr)

                        rs.result = truncate(val)
                    elif op in ("ST", "STI", "PUSH"):
                        addr = (
                            rs.imm
                            if op == "STI"
                            else (rs.spec_sp if op == "PUSH" else rs.val_rd)
                        )
                        val = v1
                        rs.mem_addr = addr
                        rs.store_val = val
                    elif op in ("JMP", "JNZ", "JE", "JNE", "JL", "JGE", "CALL", "RET"):
                        br_taken = False
                        br_target = rs.target
                        flags = rs.vj
                        zf = (flags >> 1) & 1 if rs.qj is None else self.zf
                        sf = flags & 1 if rs.qj is None else self.sf
                        if op == "JMP":
                            br_taken = False
                        elif op == "JNZ" and v1 != 0:
                            br_taken = True
                        elif op == "JE" and zf == 1:
                            br_taken = True
                        elif op == "JNE" and zf == 0:
                            br_taken = True
                        elif op == "JL" and sf == 1:
                            br_taken = True
                        elif op == "JGE" and sf == 0:
                            br_taken = True
                        elif op in ("CALL", "RET"):
                            br_taken = False

                        rs.branch_taken = br_taken
                        rs.branch_target = br_target

        # =====================================================================
        # STAGE 4: ISSUE (Out-of-Order across Reservation Stations)
        # =====================================================================
        # Scan RS: any entry with ready operands starts execution!
        earliest_waiting_pc = None
        for rs in self.all_rs:
            if rs.busy and not rs.executing:
                if earliest_waiting_pc is None or rs.pc < earliest_waiting_pc:
                    earliest_waiting_pc = rs.pc

        for rs in self.all_rs:
            if (
                rs.busy
                and not rs.executing
                and rs.qj is None
                and rs.qk is None
                and rs.q_rd is None
            ):
                # Operands are ready! Start execution
                rs.executing = True
                if (
                    earliest_waiting_pc is not None
                    and rs.pc > earliest_waiting_pc
                ):
                    self.ooo_issues += 1  # Executing ahead of an older waiting instruction!

                # Assign execution latency
                if rs.op in ("MUL", "DIV"):
                    rs.cycles_left = 2
                elif rs.op in ("LD", "LDI", "POP"):
                    # Memory latency modeled
                    rs.cycles_left = 1
                else:
                    rs.cycles_left = 1

        # =====================================================================
        # STAGE 5: FETCH, DECODE & DISPATCH (In-Order with Register Renaming)
        # =====================================================================
        if (
            len(self.rob) < self.rob_capacity
            and 0 <= self.pc < len(self.program)
        ):
            raw_word = self.program[self.pc]
            dec = decode_instruction(raw_word)
            op = dec["op"]
            rd = dec["rd"]
            rs1 = dec["rs1"]
            rs2 = dec["rs2"]
            imm = dec["imm"]
            target = dec["target"]

            # Determine Functional Unit type
            if op in ("LD", "ST", "LDI", "STI", "PUSH", "POP"):
                fu_type = "MEM"
            elif op in ("JMP", "JNZ", "JE", "JNE", "JL", "JGE", "CALL", "RET"):
                fu_type = "BRANCH"
            else:
                fu_type = "ALU"

            free_rs = self._find_free_rs(fu_type)
            if free_rs is not None:
                # Instruction fetch cache access
                self.memory.read(self.pc * 4)

                rob_id = self.next_rob_id
                self.next_rob_id += 1

                dest_reg = (
                    rd
                    if op
                    in (
                        "LOAD",
                        "MOV",
                        "ADD",
                        "ADDI",
                        "SUB",
                        "MUL",
                        "DIV",
                        "AND",
                        "OR",
                        "XOR",
                        "SHL",
                        "SHR",
                        "LD",
                        "LDI",
                        "POP",
                    )
                    else None
                )
                rob_entry = ROBEntry(rob_id, self.pc, op, dest_reg)
                if op in ("ST", "STI", "PUSH"):
                    rob_entry.is_store = True
                if op == "PRINT":
                    rob_entry.is_print = True
                if op == "HALT":
                    rob_entry.is_halt = True
                if fu_type == "BRANCH":
                    rob_entry.is_branch = True

                if op in ("PUSH", "CALL"):
                    rob_entry.sp_delta = -8
                elif op in ("POP", "RET"):
                    rob_entry.sp_delta = +8

                self.rob.append(rob_entry)

                # Rename operands using RAT
                free_rs.busy = True
                free_rs.rob_id = rob_id
                free_rs.op = op
                free_rs.pc = self.pc
                free_rs.imm = imm
                free_rs.target = target
                free_rs.spec_sp = self.get_speculative_sp()

                # Operand 1 (rs1)
                v1, q1 = self._get_operand(rs1)
                free_rs.vj = v1
                free_rs.qj = q1
                if op == "PRINT":
                    rob_entry.print_val = v1

                # Operand 2 (rs2)
                v2, q2 = self._get_operand(rs2)
                free_rs.vk = v2
                free_rs.qk = q2

                # Store target address in rd for ST
                if op == "ST":
                    vrd, qrd = self._get_operand(rd)
                    free_rs.val_rd = vrd
                    free_rs.q_rd = qrd

                # Register Renaming: update RAT for destination register
                if dest_reg is not None and 0 <= dest_reg < NUM_REG:
                    self.rat[dest_reg] = rob_id

                if op in ("CMP", "CMPI"):
                    self.last_flag_rob_id = rob_id

                if op in ("JE", "JNE", "JL", "JGE"):
                    if self.last_flag_rob_id is not None:
                        flag_ready = False
                        flag_val = 0
                        for entry in self.rob:
                            if entry.rob_id == self.last_flag_rob_id:
                                if entry.ready:
                                    flag_ready = True
                                    flag_val = entry.value
                                break
                        if flag_ready:
                            free_rs.vj = flag_val
                            free_rs.qj = None
                        else:
                            free_rs.qj = self.last_flag_rob_id

                # Update PC for next instruction
                if op == "JMP":
                    self.pc = target
                elif op == "CALL":
                    sp_addr = free_rs.spec_sp
                    self.memory.write(sp_addr, self.pc + 1)
                    self.pc = target
                elif op == "RET":
                    sp_addr = free_rs.spec_sp - 8
                    ret_addr, _ = self.memory.read(sp_addr)
                    self.pc = ret_addr
                else:
                    self.pc += 1
            else:
                self.stalls += 1  # Structural stall (RS full)
        elif len(self.rob) >= self.rob_capacity:
            self.stalls += 1  # Structural stall (ROB full)

        if self.pc >= len(self.program) and len(self.rob) == 0:
            self.halted = True

        return not self.halted

    def run_to_completion(self):
        max_cyc = CFG.get("max_cycles", 50000)
        while not self.halted and self.cycles < max_cyc:
            self.step()
        return self.output
