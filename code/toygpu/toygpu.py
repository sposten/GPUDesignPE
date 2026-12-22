"""PebbleGPU: a toy, cycle-counting model of ONE shader core. Needs only NumPy.

What it models: warps with execution masks, a mask stack for if/else and loops,
a scoreboard, one instruction issued per cycle, round-robin or greedy-then-oldest
scheduling, a coalescing load/store unit, one small cache, and a DRAM with a
fixed latency and a fixed bandwidth.
What it leaves out: instruction fetch, register-bank conflicts, several cores,
virtual memory, atomics, barriers, and DRAM rows and refresh.
"""
from dataclasses import dataclass, field
import numpy as np

LINE_WORDS = 8          # one cache line = 8 words of 4 bytes = 32 bytes


@dataclass
class Config:
    lanes: int = 8              # threads per warp
    warp_slots: int = 8         # warps resident at once (the "occupancy" limit)
    regs: int = 16              # registers per thread
    alu_latency: int = 4        # cycles until an ADD/MUL/MAD result can be used
    sfu_latency: int = 16       # DIV, SQRT
    sfu_interval: int = 4       # the SFU accepts one warp every 4 cycles
    hit_latency: int = 20
    dram_latency: int = 200
    dram_interval: int = 2      # DRAM moves one 32-byte line every 2 cycles
    cache_sets: int = 64
    cache_ways: int = 4         # 64 x 4 x 32 bytes = 8 KB
    scheduler: str = "rr"       # "rr" (round-robin) or "gto" (greedy, then oldest)


ALU = {
    "MOV": lambda a: a,             "ADD": lambda a, b: a + b,
    "SUB": lambda a, b: a - b,      "MUL": lambda a, b: a * b,
    "MAD": lambda a, b, c: a * b + c,
    "MIN": np.minimum,              "MAX": np.maximum,
    "FLOOR": np.floor,              "MOD": np.mod,
}
SFU = {"DIV": lambda a, b: a / b, "SQRT": np.sqrt}
CMP = {"SLT": np.less, "SGE": np.greater_equal, "SEQ": np.equal}
FLOPS = {"ADD": 1, "SUB": 1, "MUL": 1, "MAD": 2, "MIN": 1, "MAX": 1, "DIV": 1, "SQRT": 1}


def assemble(text):
    """Turn assembly text into a list of (op, operands, jump_target)."""
    prog = []
    for raw in text.splitlines():
        line = raw.split(";")[0].replace(",", " ").strip()
        if line:
            op, *args = line.split()
            prog.append([op.upper(), args, None])
    stack = []
    for pc, ins in enumerate(prog):         # match up the structured control flow
        op = ins[0]
        if op in ("IF", "LOOP"):
            stack.append((op, pc))
        elif op == "ELSE":
            kind, start = stack.pop()
            assert kind == "IF", "ELSE without IF"
            prog[start][2] = pc             # an empty IF side jumps to the ELSE
            stack.append(("IF", pc))
        elif op == "ENDIF":
            kind, start = stack.pop()
            assert kind == "IF", "ENDIF without IF"
            prog[start][2] = pc
        elif op == "ENDLOOP":
            kind, start = stack.pop()
            assert kind == "LOOP", "ENDLOOP without LOOP"
            ins[2] = start
    assert not stack, "unclosed IF or LOOP"
    assert prog[-1][0] == "EXIT", "a program must end with EXIT"
    return prog


class Cache:
    """Set-associative, least-recently-used, write-through, no allocate on write."""
    def __init__(self, sets, ways):
        self.sets = [dict() for _ in range(sets)]   # line -> cycle its data arrives
        self.ways = ways

    def lookup(self, line):
        s = self.sets[line % len(self.sets)]
        if line in s:
            s[line] = ready = s.pop(line)           # move to the most-recent end
            return ready
        return None

    def fill(self, line, ready):
        s = self.sets[line % len(self.sets)]
        if len(s) >= self.ways:
            s.pop(next(iter(s)))                    # evict the least recently used
        s[line] = ready


class Warp:
    def __init__(self, wid, n_threads, cfg):
        self.id, self.pc, self.done = wid, 0, False
        first = wid * cfg.lanes
        self.tid = np.arange(first, first + cfg.lanes, dtype=float)
        self.mask = self.tid < n_threads            # the last warp may be partly full
        self.r = np.zeros((cfg.regs, cfg.lanes))
        self.p = np.zeros((4, cfg.lanes), dtype=bool)
        self.stack = []
        self.ready_at = {}                          # scoreboard: register -> cycle


@dataclass
class Stats:
    cycles: int = 0
    issued: int = 0
    active_lanes: int = 0
    flops: int = 0
    hits: int = 0
    misses: int = 0
    dram_lines: int = 0
    lanes: int = 8
    trace: list = field(default_factory=list)       # (cycle, warp, op, active lanes)

    @property
    def lane_use(self):
        return self.active_lanes / (self.issued * self.lanes)

    @property
    def issue_use(self):
        return self.issued / self.cycles

    @property
    def hit_rate(self):
        return self.hits / max(1, self.hits + self.misses)

    def line(self):
        return (f"cycles={self.cycles:6d}  issued={self.issued:6d}  "
                f"issue%={100*self.issue_use:5.1f}  lanes%={100*self.lane_use:5.1f}  "
                f"hit%={100*self.hit_rate:5.1f}  dram_lines={self.dram_lines}")


class Core:
    def __init__(self, cfg=None):
        self.cfg = cfg or Config()

    # ---- operands and timing ------------------------------------------------
    def value(self, w, name):
        if name[0] == "r":
            return w.r[int(name[1:])]
        if name == "tid":
            return w.tid
        return np.full(self.cfg.lanes, float(name.lstrip("#")))

    def ready_cycle(self, w, prog):
        """Earliest cycle at which this warp's next instruction could issue."""
        op, args, _ = prog[w.pc]
        t = max((w.ready_at.get(a, 0) for a in args), default=0)
        if op in SFU:
            t = max(t, self.sfu_free)
        if op in ("LD", "ST"):
            t = max(t, self.lsu_free)
        return t

    # ---- memory -------------------------------------------------------------
    def access(self, w, addr, is_store, now):
        """Coalesce the active lanes' addresses into lines; return finish cycle."""
        cfg, finish = self.cfg, now
        lines = np.unique(addr[w.mask].astype(int) // LINE_WORDS)
        self.lsu_free = now + max(1, len(lines))    # one line per cycle
        for k, line in enumerate(lines):
            t = now + k
            ready = self.cache.lookup(line)
            if is_store:
                start = max(t, self.dram_free)
                self.dram_free = start + cfg.dram_interval
                self.stats.dram_lines += 1
            elif ready is not None:
                self.stats.hits += 1                # present, or already on its way
                finish = max(finish, t + cfg.hit_latency, ready)
            else:
                self.stats.misses += 1
                self.stats.dram_lines += 1
                start = max(t, self.dram_free)
                self.dram_free = start + cfg.dram_interval
                ready = start + cfg.dram_latency
                self.cache.fill(line, ready)
                finish = max(finish, ready)
        return finish

    # ---- execute one instruction --------------------------------------------
    def issue(self, w, prog, mem, now):
        cfg, st = self.cfg, self.stats
        op, args, target = prog[w.pc]
        m = w.mask
        st.issued += 1
        st.active_lanes += int(m.sum())
        st.flops += FLOPS.get(op, 0) * int(m.sum())
        st.trace.append((now, w.id, op, int(m.sum())))
        w.pc += 1
        if op in ALU or op in SFU:
            src = [self.value(w, a) for a in args[1:]]
            with np.errstate(all="ignore"):
                out = (ALU.get(op) or SFU[op])(*src)
            w.r[int(args[0][1:])][m] = out[m]
            slow = op in SFU
            w.ready_at[args[0]] = now + (cfg.sfu_latency if slow else cfg.alu_latency)
            if slow:
                self.sfu_free = now + cfg.sfu_interval
        elif op in CMP:
            out = CMP[op](self.value(w, args[1]), self.value(w, args[2]))
            w.p[int(args[0][1:])][m] = out[m]
            w.ready_at[args[0]] = now + cfg.alu_latency
        elif op == "LD":                            # LD rd, raddr, #base
            addr = self.value(w, args[1]) + self.value(w, args[2])
            w.r[int(args[0][1:])][m] = mem[addr[m].astype(int)]
            w.ready_at[args[0]] = self.access(w, addr, False, now)
        elif op == "ST":                            # ST rs, raddr, #base
            addr = self.value(w, args[1]) + self.value(w, args[2])
            mem[addr[m].astype(int)] = self.value(w, args[0])[m]
            self.access(w, addr, True, now)
        elif op == "IF":                            # remember the mask, then narrow it
            p = w.p[int(args[0][1:])]
            w.stack.append((m.copy(), m & ~p))
            w.mask = m & p
            if not w.mask.any():
                w.pc = target                       # nobody took this side: skip it
        elif op == "ELSE":
            outer, other = w.stack[-1]
            w.mask = other.copy()
            if not w.mask.any():
                w.pc = target
        elif op == "ENDIF":
            w.mask = w.stack.pop()[0]
        elif op == "LOOP":
            w.stack.append((m.copy(), None))
        elif op == "BREAK":                         # lanes with p set leave the loop
            w.mask = m & ~w.p[int(args[0][1:])]
        elif op == "ENDLOOP":
            if w.mask.any():
                w.pc = target + 1                   # someone is still looping
            else:
                w.mask = w.stack.pop()[0]
        elif op == "EXIT":
            w.done = True
        else:
            raise ValueError(f"unknown instruction {op}")

    # ---- the clock ----------------------------------------------------------
    def pick(self, ready):
        """Choose one warp from the list of ready warps."""
        if self.cfg.scheduler == "gto":
            for w in ready:
                if w.id == self.last:               # greedy: stay on the same warp
                    return w
            return min(ready, key=lambda w: w.id)   # then the oldest
        after = [w for w in ready if w.id > self.last]
        return min(after or ready, key=lambda w: w.id)

    def run(self, source, n_threads, mem):
        cfg, prog = self.cfg, assemble(source)
        self.stats = Stats(lanes=cfg.lanes)
        self.cache = Cache(cfg.cache_sets, cfg.cache_ways)
        self.sfu_free = self.lsu_free = self.dram_free = 0
        self.last = -1
        waiting = list(range(-(-n_threads // cfg.lanes)))
        resident, now = [], 0
        while waiting or resident:
            while waiting and len(resident) < cfg.warp_slots:
                resident.append(Warp(waiting.pop(0), n_threads, cfg))
            when = [self.ready_cycle(w, prog) for w in resident]
            ready = [w for w, t in zip(resident, when) if t <= now]
            if not ready:
                now = min(when)                     # everyone is stalled: skip ahead
                continue
            w = self.pick(ready)
            self.last = w.id
            self.issue(w, prog, mem, now)
            if w.done:
                resident.remove(w)
            now += 1
        self.stats.cycles = max(now, self.dram_free)
        return self.stats
