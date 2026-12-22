"""Run with:  python -m unittest -v   (from this folder)"""
import unittest
import numpy as np
from toygpu import Config, Core, assemble
import kernels as K


class Functional(unittest.TestCase):
    def test_vecadd(self):
        for n in (64, 100, 1):                      # 100 leaves a part-full last warp
            rng = np.random.default_rng(0)
            mem = np.concatenate([rng.random(2*n), np.zeros(n)])
            Core().run(K.vecadd(n), n, mem)
            np.testing.assert_allclose(mem[2*n:], mem[:n] + mem[n:2*n])

    def test_matmul_both_layouts_both_schedulers(self):
        n = 12
        rng = np.random.default_rng(1)
        a, b = rng.random((n, n)), rng.random((n, n))
        for transposed in (False, True):
            for sched in ("rr", "gto"):
                stored = b.T if transposed else b
                mem = np.concatenate([a.ravel(), stored.ravel(), np.zeros(n*n)])
                Core(Config(scheduler=sched)).run(K.matmul(n, transposed), n*n, mem)
                np.testing.assert_allclose(mem[2*n*n:].reshape(n, n), a @ b)

    def test_branch_result_does_not_depend_on_masking(self):
        def expect(t, run):
            m, c = (1.01, 0.5) if (t // run) % 2 == 0 else (0.99, 0.25)
            v = float(t)
            for _ in range(8):
                v = v*m + c
            return v
        for run in (1, 3, 8, 64):
            mem = np.zeros(64)
            Core().run(K.branchy(run), 64, mem)
            np.testing.assert_allclose(mem, [expect(t, run) for t in range(64)])

    def test_variable_loops_including_zero_trips(self):
        n = 40
        counts = np.random.default_rng(2).integers(0, 12, n).astype(float)
        mem = np.concatenate([counts, np.zeros(n)])
        Core().run(K.varloop(n), n, mem)
        np.testing.assert_allclose(mem[n:], 2 - 2*0.5**counts)

    def test_raster_covers_the_same_pixels_for_every_tiling(self):
        w, h = 32, 16
        images = []
        for tile in ((8, 1), (4, 2), (1, 8)):
            mem = np.concatenate([np.ones(w*h), np.zeros(w*h)])
            Core().run(K.raster(w, h, tile), w*h, mem)
            images.append(mem.copy())
        np.testing.assert_array_equal(images[0], images[1])
        np.testing.assert_array_equal(images[0], images[2])
        (x0, y0), (x1, y1), (x2, y2) = K.TRI
        area = abs((x1-x0)*(y2-y0) - (y1-y0)*(x2-x0)) / 2
        covered = int((images[0][w*h:] > 0).sum())
        self.assertLess(abs(covered - area), 12)    # pixel count is close to the area


class Timing(unittest.TestCase):
    def test_dependent_alu_chain(self):
        # 10 dependent MOV/ADDs on one warp: one issue every alu_latency cycles
        src = "MOV r1, #0\n" + "ADD r1, r1, #1\n"*9 + "EXIT"
        s = Core().run(src, 8, np.zeros(1))
        self.assertEqual(s.cycles, 9*4 + 1 + 1)

    def test_four_warps_hide_a_four_cycle_alu(self):
        src = "MOV r1, #0\n" + "ADD r1, r1, #1\n"*9 + "EXIT"
        s = Core(Config(warp_slots=4)).run(src, 32, np.zeros(1))
        self.assertEqual(s.cycles, 4*11)            # every cycle issues something
        self.assertEqual(s.issue_use, 1.0)

    def test_single_miss_costs_the_dram_latency(self):
        s = Core().run("LD r1, tid, #0\nADD r1, r1, #1\nEXIT", 8, np.zeros(8))
        self.assertEqual((s.misses, s.hits, s.cycles), (1, 0, 202))

    def test_coalescing(self):
        mem = np.zeros(4096)
        near = Core().run("LD r1, tid, #0\nEXIT", 8, mem)
        far = Core().run("MUL r2, tid, #8\nLD r1, r2, #0\nEXIT", 8, mem)
        self.assertEqual((near.dram_lines, far.dram_lines), (1, 8))

    def test_uniform_branch_skips_the_other_side(self):
        mem = np.zeros(64)
        mixed = Core().run(K.branchy(1), 64, mem)
        uniform = Core().run(K.branchy(8), 64, mem)
        self.assertEqual(mixed.issued - uniform.issued, 8*8)
        self.assertLess(mixed.lane_use, uniform.lane_use)

    def test_never_beats_the_roofline(self):
        for mads in (1, 4, 16):
            s = Core().run(K.intensity(mads), 512, np.ones(512))
            self.assertLessEqual(s.flops / s.cycles, min(16, 16*(s.flops/(s.dram_lines*32))) + 1e-9)


class Assembler(unittest.TestCase):
    def test_bad_programs_are_rejected(self):
        for bad in ("IF p0\nEXIT", "ENDIF\nEXIT", "MOV r1, #0"):
            with self.assertRaises((AssertionError, IndexError)):
                assemble(bad)


if __name__ == "__main__":
    unittest.main()
