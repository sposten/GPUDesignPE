"""Back-of-the-envelope models used in the guide. Standard library only."""
import math


# ---- die yield ---------------------------------------------------------------
def dies_per_wafer(area_mm2, wafer_mm=300):
    """Common estimate: wafer area over die area, minus the partial dies at the edge."""
    d = wafer_mm
    return int(math.pi * (d/2)**2 / area_mm2 - math.pi * d / math.sqrt(2 * area_mm2))


def poisson_yield(area_mm2, d0_per_cm2):
    """Chance that a die has zero defects, if defects land at random."""
    return math.exp(-area_mm2 / 100 * d0_per_cm2)


def salvage_yield(area_mm2, d0, n_cores, core_fraction, spare):
    """Yield when up to `spare` of `n_cores` identical cores may be bad.

    core_fraction = share of the die covered by those cores. Defects anywhere
    else kill the die in this model.
    """
    core_ok = poisson_yield(area_mm2 * core_fraction / n_cores, d0)
    rest_ok = poisson_yield(area_mm2 * (1 - core_fraction), d0)
    cores = sum(math.comb(n_cores, k) * (1 - core_ok)**k * core_ok**(n_cores - k)
                for k in range(spare + 1))
    return rest_ok * cores


# ---- roofline ----------------------------------------------------------------
def roofline(peak_flops, bytes_per_s, intensity):
    return min(peak_flops, bytes_per_s * intensity)


# ---- frame-buffer traffic, immediate mode vs tiles ---------------------------
def frame_traffic_gb_s(width, height, fps, overdraw, tiled, color=4, depth=4):
    """Very rough. Immediate mode: every fragment reads and writes depth and
    writes color in DRAM. Tiled: only the finished color leaves the chip."""
    pixels = width * height
    per_pixel = color if tiled else overdraw * (2 * depth + color)
    return pixels * per_pixel * fps / 1e9


# ---- a systolic array, cycle by cycle ----------------------------------------
def systolic_matmul(a, b):
    """Output-stationary N x N array. Rows of A enter from the left and columns
    of B from the top, each delayed by one more cycle. Returns (C, cycles)."""
    n = len(a)
    acc = [[0] * n for _ in range(n)]
    right = [[None] * n for _ in range(n)]      # A value held by each cell
    down = [[None] * n for _ in range(n)]       # B value held by each cell
    cycles = 3 * n - 2
    for t in range(cycles):
        new_r = [[None] * n for _ in range(n)]
        new_d = [[None] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                x = right[i][j-1] if j else (a[i][t-i] if 0 <= t-i < n else None)
                y = down[i-1][j] if i else (b[t-j][j] if 0 <= t-j < n else None)
                if x is not None and y is not None:
                    acc[i][j] += x * y
                new_r[i][j], new_d[i][j] = x, y
        right, down = new_r, new_d
    return acc, cycles


# ---- small floating-point formats --------------------------------------------
def fp_info(exp_bits, man_bits, ieee=True):
    """Largest value, smallest normal value, and spacing just above 1.0."""
    bias = 2**(exp_bits - 1) - 1
    if ieee:                                    # top exponent reserved for inf/NaN
        top, frac = 2**exp_bits - 2 - bias, 2 - 2.0**-man_bits
    else:                                       # only the all-ones pattern is NaN
        top, frac = 2**exp_bits - 1 - bias, 2 - 2 * 2.0**-man_bits
    return frac * 2.0**top, 2.0**(1 - bias), 2.0**-man_bits


# ---- ray vs box (slab test) --------------------------------------------------
def ray_box(origin, inv_dir, lo, hi):
    t0, t1 = 0.0, math.inf
    for o, d, l, h in zip(origin, inv_dir, lo, hi):
        a, b = (l - o) * d, (h - o) * d
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    return t0 <= t1


if __name__ == "__main__":
    print("== yield, D0 = 0.10 defects per cm^2 (an example value, not a foundry figure)")
    for area in (100, 200, 400, 800):
        n, y = dies_per_wafer(area), poisson_yield(area, 0.10)
        print(f"{area} mm^2: {n} dies per wafer, yield {100*y:.1f}%, about {n*y:.0f} good")
    for d0 in (0.05, 0.10, 0.20, 0.40):
        print(f"D0={d0:.2f}: 800 mm^2 yields {100*poisson_yield(800, d0):.1f}%, "
              f"four 200 mm^2 dies yield {100*poisson_yield(200, d0):.1f}% each")
    for spare in (0, 4, 8, 12):
        print(f"800 mm^2, 96 cores on 60% of the die, {spare} may be bad: "
              f"{100*salvage_yield(800, 0.10, 96, 0.60, spare):.1f}%")

    print("== roofline: RTX 5090 (published: 21,760 lanes, 2.407 GHz boost, 1,792 GB/s)")
    peak = 21760 * 2 * 2.407e9
    bw = 1792e9
    print(f"peak {peak/1e12:.1f} TFLOPS, knee {peak/bw:.1f} flops/byte")
    for name, i in (("vector add", 1/12), ("5-point stencil", 5/8), ("n-body-like", 100)):
        print(f"{name}: {i:.3f} flops/byte -> {roofline(peak, bw, i)/1e12:.3f} TFLOPS "
              f"({100*roofline(peak, bw, i)/peak:.1f}% of peak)")

    print("== frame-buffer traffic, 2560x1440 at 60 frames/s, overdraw 3")
    for tiled in (False, True):
        print("tiled    " if tiled else "immediate", f"{frame_traffic_gb_s(2560, 1440, 60, 3, tiled):.2f} GB/s")

    print("== systolic 4x4")
    a = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 1, 2, 3], [4, 5, 6, 7]]
    b = [[1, 0, 2, 0], [0, 1, 0, 2], [3, 0, 1, 0], [0, 3, 0, 1]]
    c, cyc = systolic_matmul(a, b)
    want = [[sum(a[i][k]*b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
    print("correct:", c == want, " cycles:", cyc, " multiplies:", 4**3)

    print("== number formats: largest, smallest normal, spacing above 1")
    for name, e, m, ieee in (("FP32", 8, 23, True), ("FP16", 5, 10, True), ("BF16", 8, 7, True),
                             ("FP8 E5M2", 5, 2, True), ("FP8 E4M3", 4, 3, False)):
        hi, lo, eps = fp_info(e, m, ieee)
        print(f"{name:9s} {hi:.4g}  {lo:.3g}  {eps:.3g}")
    fp4 = sorted({(1 + m/2) * 2.0**(e-1) if e else m/2 for e in range(4) for m in range(2)})
    print("FP4 E2M1 magnitudes:", fp4)

    print("== HBM4 stack:", 2048 * 8e9 / 8 / 1e12, "TB/s; GDDR7 512-bit at 28 Gb/s:",
          512 * 28 / 8, "GB/s")
    print("ray hits box:", ray_box((0, 0, -5), (math.inf, math.inf, 1.0), (-1, -1, -1), (1, 1, 1)))
