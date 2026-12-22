"""Every PebbleGPU number printed in the guide comes from this script."""
import numpy as np
from toygpu import Config, Core
import kernels as K


def title(s):
    print(f"\n== {s}")


def fresh(n_words, value=1.0):
    return np.full(n_words, value)


def main():
    title("vecadd, 1024 threads, by resident warps (round-robin)")
    n = 1024
    for slots in (1, 2, 4, 8, 16, 32, 64):
        s = Core(Config(warp_slots=slots)).run(K.vecadd(n), n, fresh(3*n))
        print(f"warps={slots:3d}  {s.line()}")

    title("matmul 32x32: how B is stored, and which scheduler")
    n = 32
    rng = np.random.default_rng(1)
    a, b = rng.random((n, n)), rng.random((n, n))
    for transposed in (False, True):
        for sched in ("rr", "gto"):
            mem = np.concatenate([a.ravel(), (b.T if transposed else b).ravel(), np.zeros(n*n)])
            s = Core(Config(scheduler=sched)).run(K.matmul(n, transposed), n*n, mem)
            assert np.allclose(mem[2*n*n:].reshape(n, n), a @ b)
            print(f"B {'by columns' if transposed else 'by rows   '} {sched:3s}  {s.line()}")

    title("registers cost occupancy: 256 registers per lane to share, vecadd")
    for regs in (4, 8, 16, 32, 64):
        s = Core(Config(warp_slots=256//regs)).run(K.vecadd(1024), 1024, fresh(3*1024))
        print(f"regs/thread={regs:3d}  warps={256//regs:3d}  cycles={s.cycles:6d}")

    title("branchy, 1024 threads: length of each run of same-way threads")
    for run in (1, 2, 4, 8, 16, 1024):
        s = Core().run(K.branchy(run), 1024, fresh(1024))
        print(f"run={run:4d}  {s.line()}")

    title("variable loops, 1024 threads: same work, two orders")
    counts = np.random.default_rng(3).geometric(0.1, 1024).clip(0, 60).astype(float)
    for name, c in (("shuffled", counts), ("sorted", np.sort(counts))):
        s = Core().run(K.varloop(1024), 1024, np.concatenate([c, np.zeros(1024)]))
        print(f"{name:9s} {s.line()}")

    title("stride, 1024 threads, one load each, 16 warps")
    for stride in (1, 2, 4, 8, 16):
        s = Core(Config(warp_slots=16)).run(K.strided(stride), 1024, fresh(1024*16))
        print(f"stride={stride:2d}  {s.line()}")

    title("scheduler vs cache: 16 warps, 32 private lines each, 4 passes, 8 KB cache")
    for sched in ("rr", "gto"):
        s = Core(Config(warp_slots=16, scheduler=sched)).run(
            K.private_walk(32, 4), 128, fresh(16*32*8))
        print(f"{sched:3s} slots=16  {s.line()}")
    for slots in (8, 4):
        s = Core(Config(warp_slots=slots)).run(K.private_walk(32, 4), 128, fresh(16*32*8))
        print(f"rr  slots={slots:2d}  {s.line()}")

    title("triangle, 32x16 pixels: shape of each warp's footprint")
    w, h = 32, 16
    for tile in ((8, 1), (4, 2), (1, 8)):
        mem = np.concatenate([np.ones(w*h), np.zeros(w*h)])
        s = Core().run(K.raster(w, h, tile), w*h, mem)
        print(f"tile={tile[0]}x{tile[1]}  {s.line()}")
    z = mem[:w*h].reshape(h, w)
    for row in z:
        print("  " + "".join("." if v == 1 else str(int(v*10)) for v in row))

    title("roofline: flops per byte vs flops per cycle, 64 warps")
    for mads in (1, 2, 4, 8, 16, 32, 64):
        s = Core(Config(warp_slots=64)).run(K.intensity(mads), 4096, fresh(4096))
        oi = s.flops / (s.dram_lines * 32)
        print(f"mads={mads:3d}  flops/byte={oi:5.2f}  flops/cycle={s.flops/s.cycles:5.2f}"
              f"  ceiling={min(16, 16*oi):5.2f}")


if __name__ == "__main__":
    main()
