#!/usr/bin/env python3
"""Rebuild every SVG figure in "The Pro Enough Guide to Modern GPU Design".

Run from the repo root:
  uv run --no-project --with numpy --with matplotlib python figures/make_figures.py
Figures 1, 2 and 12 run the toy simulator; figure 13 reads code/metal/results.txt.
Palette: blue and orange plus ink and gray, always with a second cue
(label, hatch, marker or dash), so nothing depends on color alone.
"""
import math
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parent / "code" / "toygpu"))
import kernels as K
import models as M
from toygpu import Config, Core

BLUE, ORANGE, INK, GRAY = "#2563eb", "#ea580c", "#0f172a", "#64748b"
LBLUE, LORANGE, LGRAY = "#dbeafe", "#ffedd5", "#f1f5f9"
plt.rcParams.update({
    "svg.fonttype": "path", "font.size": 10.5, "axes.labelsize": 10.5,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white",
    "legend.frameon": False, "lines.linewidth": 2, "hatch.linewidth": 0.7,
})


def save(fig, name):
    fig.savefig(HERE / f"{name}.svg", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("wrote", name)


def canvas(w, h, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text="", fc="white", ec=INK, size=10, hatch=None, weight="normal", lw=1.2):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, hatch=hatch))
    if text:
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=size, weight=weight)


def arrow(ax, a, b, color=INK, style="-|>", lw=1.4, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color,
                                 lw=lw, ls=ls, shrinkA=0, shrinkB=0))


# 1. One warp waits; four warps overlap their waits ------------------------------
def fig_timeline():
    fig, axs = plt.subplots(2, 1, figsize=(6.6, 3.5), sharex=True,
                            gridspec_kw={"height_ratios": [1.3, 2.6], "hspace": 0.45})
    for ax, slots in zip(axs, (1, 4)):
        s = Core(Config(warp_slots=slots, dram_latency=40)).run(K.vecadd(32), 32, np.ones(96))
        rows = 4
        for t, w, op, _ in s.trace:
            y = rows - 1 - w
            mem = op in ("LD", "ST")
            ax.add_patch(Rectangle((t, y + .12), 1, .76, fc=BLUE if not mem else ORANGE,
                                   ec="white", lw=.3, hatch="///" if mem else None))
        for w in range(rows):
            ts = [t for t, ww, _, _ in s.trace if ww == w]
            ax.plot([min(ts), max(ts)], [rows - 1 - w + .5]*2, color=GRAY, lw=1, ls=":", zorder=0)
        ax.set_ylim(0, rows); ax.set_yticks(np.arange(rows) + .5, [f"warp {rows-1-i}" for i in range(rows)], fontsize=9)
        ax.set_title(f"{slots} warp{'s' if slots > 1 else ''} resident: {s.cycles} cycles", fontsize=10.5, loc="left")
        ax.axvline(s.cycles, color=INK, lw=1, ls="--")
    axs[1].set_xlim(0, 196); axs[1].set_xlabel("cycle")
    axs[1].add_patch(Rectangle((112, 2.55), 4, .8, fc=ORANGE, hatch="///", ec="white", lw=.3))
    axs[1].text(118, 2.95, "load or store issues", va="center", fontsize=9.5)
    axs[1].add_patch(Rectangle((112, 1.45), 4, .8, fc=BLUE, ec="white"))
    axs[1].text(118, 1.85, "other instruction issues", va="center", fontsize=9.5)
    axs[1].plot([111, 117], [.7, .7], color=GRAY, lw=1, ls=":")
    axs[1].text(119, .7, "waiting for data", va="center", fontsize=9.5)
    save(fig, "fig01_warp_timeline")


# 2. Execution mask over an if/else ------------------------------------------------
def fig_mask():
    s = Core(Config(warp_slots=1)).run(K.branchy(3, 2), 8, np.ones(8))
    ops = [op for _, _, op, _ in s.trace]
    a, e, z = ops.index("IF"), ops.index("ELSE"), ops.index("ENDIF")
    left = [(t // 3) % 2 == 0 for t in range(8)]
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    for col, op in enumerate(ops):
        for lane in range(8):
            on = True if col <= a or col > z else (left[lane] if col <= e else not left[lane])
            side = "L" if a < col < e else "R" if e < col < z else ""
            fc = LGRAY if not on else ORANGE if side == "R" else BLUE
            ax.add_patch(Rectangle((col + .05, 7 - lane + .06), .9, .88, fc=fc,
                                   ec=GRAY if not on else "white", lw=.8,
                                   hatch="///" if on and side == "R" else None))
            if not on:
                ax.text(col + .5, 7 - lane + .5, "off", ha="center", va="center", fontsize=8, color=GRAY)
    ax.set_xlim(0, len(ops)); ax.set_ylim(0, 8)
    ax.set_yticks(np.arange(8) + .5, [f"lane {7-i}" for i in range(8)], fontsize=9)
    ax.set_xticks(np.arange(len(ops)) + .5, ops, rotation=60, fontsize=9, ha="right", rotation_mode="anchor")
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0)
    ax.text(a + 1, 8.15, "if side", fontsize=10, color=BLUE, weight="bold")
    ax.text(e + 1, 8.15, "else side", fontsize=10, color=ORANGE, weight="bold")
    save(fig, "fig02_execution_mask")


# 3. A shader core ------------------------------------------------------------------
def fig_core():
    fig, ax = canvas(6.6, 4.5, 100, 72)
    box(ax, 2, 62, 96, 8, "Instruction cache, fetch and decode", LGRAY)
    box(ax, 2, 50, 58, 8, "Warp slots: one PC and mask each", LBLUE, BLUE)
    box(ax, 63, 50, 35, 8, "Scoreboard: who is ready?", LBLUE, BLUE)
    box(ax, 2, 39, 96, 7, "Scheduler: pick a ready warp and issue it", BLUE, BLUE)
    ax.texts[-1].set_color("white")
    box(ax, 2, 27, 96, 8, "Vector register file (the biggest memory in the core)", LGRAY, weight="bold")
    for i in range(8):
        box(ax, 2 + i*5.6, 12, 4.9, 10, "ALU", LBLUE, BLUE, 8)
    for x, w, t in ((48, 11.5, "SFU\n1/x, sin"), (61, 12, "Matrix\nengine"), (74.5, 11, "Texture\nunit"), (87, 11, "RT\nunit")):
        box(ax, x, 12, w, 10, t, LORANGE, ORANGE, 8.6)
    ax.text(24, 9.3, "general lanes", ha="center", fontsize=8.8, color=BLUE)
    ax.text(73, 9.3, "specialists", ha="center", fontsize=8.8, color=ORANGE)
    box(ax, 2, 1, 96, 6, "L1 cache + scratchpad (shared / group / threadgroup memory)", LGRAY)
    for y0, y1 in ((62, 58), (50, 46), (39, 35), (27, 22)):
        arrow(ax, (50, y0), (50, y1))
    save(fig, "fig03_shader_core")


# 4. Roofline for a published part ---------------------------------------------------
def fig_roofline():
    peak, bw = 21760 * 2 * 2.407, 1792.0            # GFLOPS, GB/s
    x = np.logspace(-2, 3.3, 200)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.loglog(x, np.minimum(peak, bw*x), color=INK, lw=2.4)
    knee = peak / bw
    ax.plot([knee]*2, [10, peak], color=GRAY, ls=":", lw=1.4)
    ax.text(knee*1.12, 25, f"knee\n{knee:.0f} flops/byte", fontsize=9.5, color=GRAY)
    ax.text(.013, 2600, "slope = 1,792 GB/s\n(memory-bound)", fontsize=9.8, color=BLUE)
    ax.text(75, peak*1.3, "flat = 104.8 TFLOPS\n(compute-bound)", fontsize=9.8, color=ORANGE)
    for n, i, mk, dx, dy in (("vector add", 1/12, "o", 1.35, .55), ("5-point stencil", 5/8, "s", 1.35, .55), ("n-body-like", 100, "^", 1.1, .38)):
        c = ORANGE if i > knee else BLUE
        y = min(peak, bw*i)
        ax.plot(i, y, mk, color=c, ms=9)
        ax.text(i*dx, y*dy, n, fontsize=9.8)
    ax.set_ylim(10, 9e5); ax.set_xlim(.01, 2000)
    ax.set_xlabel("operational intensity (flops per byte moved)")
    ax.set_ylabel("attainable GFLOPS")
    save(fig, "fig04_roofline")


# 5. Edge functions and quads ---------------------------------------------------------
def fig_raster():
    tri = np.array([(1.2, 1.1), (10.6, 3.2), (4.3, 7.2)])
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    def inside(px, py):
        s = []
        for i in range(3):
            (ax_, ay), (bx, by) = tri[i], tri[(i+1) % 3]
            s.append((bx-ax_)*(py-ay) - (by-ay)*(px-ax_))
        return min(s) >= 0
    cov = np.array([[inside(x+.5, y+.5) for x in range(12)] for y in range(8)])
    n_cov = n_help = 0
    for y in range(8):
        for x in range(12):
            q = cov[y//2*2:y//2*2+2, x//2*2:x//2*2+2].any()
            if cov[y, x]:
                n_cov += 1
                ax.add_patch(Rectangle((x, y), 1, 1, fc="#93b4f5", ec="white", lw=.6))
                ax.plot(x+.5, y+.5, "o", color=BLUE, ms=4)
            elif q:
                n_help += 1
                ax.add_patch(Rectangle((x, y), 1, 1, fc=LORANGE, ec=ORANGE, lw=0, hatch="///"))
                ax.plot(x+.5, y+.5, "x", color=ORANGE, ms=6, mew=1.8)
            else:
                ax.plot(x+.5, y+.5, ".", color=GRAY, ms=3)
    for i in range(0, 13, 2): ax.plot([i, i], [0, 8], color=INK, lw=.7)
    for i in range(0, 9, 2): ax.plot([0, 12], [i, i], color=INK, lw=.7)
    ax.add_patch(Polygon(tri, fc="none", ec=INK, lw=2.4))
    ax.set_xlim(0, 12); ax.set_ylim(8, 0); ax.set_aspect("equal"); ax.axis("off")
    ax.text(0, 8.55, f"● covered pixel ({n_cov})", color=BLUE, fontsize=10)
    ax.text(4.2, 8.55, f"✕ helper pixel ({n_help})", color=ORANGE, fontsize=10)
    ax.text(8.1, 8.55, "heavy squares = 2×2 quads", fontsize=10)
    print("   covered", n_cov, "helpers", n_help)
    save(fig, "fig05_raster_quads")


# 6. Immediate mode vs tiles -------------------------------------------------------------
def fig_tiles():
    fig, ax = canvas(6.7, 3.9, 134, 78)
    ax.text(1, 74, "Immediate mode", weight="bold", fontsize=11)
    ax.text(1, 34, "Tile-based", weight="bold", fontsize=11)
    def row(y, items):
        for i, (x, w, t, fc, ec) in enumerate(items):
            box(ax, x, y, w, 13, t, fc, ec, 8.8)
            if i: arrow(ax, (items[i-1][0] + items[i-1][1], y+6.5), (x, y+6.5))
    row(56, [(1, 21, "Vertex\nwork", LGRAY, INK), (30, 23, "Rasterize", LGRAY, INK), (61, 26, "Shade\nfragments", LBLUE, BLUE), (95, 22, "ROPs", LGRAY, INK)])
    box(ax, 30, 41, 87, 7, "DRAM: color and depth, touched for every fragment", LORANGE, ORANGE, 9, hatch=None)
    for x in (100, 106, 112): arrow(ax, (x, 56), (x, 48), ORANGE, "<|-|>", 2)
    row(16, [(1, 21, "Vertex\nwork", LGRAY, INK), (30, 23, "Sort into\ntile lists", LGRAY, INK), (61, 26, "Per tile:\nraster, shade", LBLUE, BLUE), (95, 22, "Tile memory\n(on chip)", LBLUE, BLUE)])
    box(ax, 30, 1, 87, 7, "DRAM: tile lists, then finished color once per tile", LORANGE, ORANGE, 9)
    arrow(ax, (38, 16), (38, 8), ORANGE, lw=2)
    arrow(ax, (66, 8), (66, 16), ORANGE, lw=2)
    arrow(ax, (106, 16), (106, 8), ORANGE, lw=2)
    ax.text(118.5, 22.5, "touched\nfor every\nfragment", fontsize=8.6, color=BLUE, va="center")
    save(fig, "fig06_immediate_vs_tiled")


# 7. A two-level box tree --------------------------------------------------------------------
def fig_bvh():
    fig, axs = plt.subplots(1, 2, figsize=(6.7, 3.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    rng = np.random.default_rng(4)
    groups = {"B": (1.6, 6.2), "C": (6.7, 6.4), "D": (3.1, 1.7), "E": (8.3, 2.0)}
    o, d = np.array([-.4, 7.2]), np.array([10.9, -6.2])
    hits = {}
    for n, (cx, cy) in groups.items():
        pts = []
        for k in range(3):
            c = np.array([cx, cy]) + [(k-1)*1.05, rng.uniform(-.5, .5)]
            a = rng.uniform(0, 2*math.pi) + np.array([0, 2.0, 4.1])
            t = c + .5*np.column_stack([np.cos(a), np.sin(a)]); pts.append(t)
            ax.add_patch(Polygon(t, fc=GRAY, ec=INK, lw=.8, alpha=.75))
        P = np.concatenate(pts); lo, hi = P.min(0)-.12, P.max(0)+.12
        hit = M.ray_box(o, 1/d, lo, hi); hits[n] = hit
        ax.add_patch(Rectangle(lo, *(hi-lo), fc="none", ec=BLUE if hit else ORANGE, lw=2.2, ls="-" if hit else "--"))
        ax.text(hi[0] if n == "E" else lo[0], hi[1]+.12, n + (" hit" if hit else " miss"), fontsize=10, weight="bold", color=BLUE if hit else ORANGE, ha="right" if n == "E" else "left")
    ax.add_patch(Rectangle((-.2, .1), 10.5, 8.2, fc="none", ec=INK, lw=1.4)); ax.text(9.7, 7.6, "A", weight="bold")
    arrow(ax, o, o+d*1.03, INK, lw=1.8); ax.text(-.4, 8.55, "ray", fontsize=10)
    ax.set_xlim(-.6, 11.1); ax.set_ylim(-.1, 9); ax.set_aspect("equal"); ax.axis("off")
    ax = axs[1]; ax.set_xlim(0, 10); ax.set_ylim(0, 9); ax.axis("off")
    box(ax, 4, 6.8, 2, 1.3, "A", "white", INK, 11, weight="bold")
    for i, n in enumerate("BCDE"):
        x = .3 + i*2.45; h = hits[n]
        ax.plot([5, x+1], [6.8, 5], color=BLUE if h else ORANGE, lw=1.6, ls="-" if h else "--")
        box(ax, x, 3.7, 2, 1.3, n, LBLUE if h else "white", BLUE if h else ORANGE, 11, weight="bold")
        ax.text(x+1, 2.7, "test 3\ntriangles" if h else "skip", ha="center", va="center", fontsize=9)
    nh = sum(hits.values())
    ax.text(5, .9, f"5 box tests + {3*nh} triangle tests\ninstead of 12 triangle tests", ha="center", fontsize=9.6)
    print("   bvh hits", hits)
    save(fig, "fig07_bvh")


# 8. Number formats ----------------------------------------------------------------------------
def fig_formats():
    fmts = [("FP32", 8, 23), ("FP16", 5, 10), ("BF16", 8, 7), ("FP8 E5M2", 5, 2), ("FP8 E4M3", 4, 3), ("FP4 E2M1", 2, 1)]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    for r, (n, e, m) in enumerate(fmts):
        y = len(fmts)-1-r
        for i in range(1+e+m):
            kind = 0 if i == 0 else 1 if i <= e else 2
            ax.add_patch(Rectangle((i, y+.12), 1, .72, fc=(INK, ORANGE, BLUE)[kind], ec="white", lw=.8,
                                   hatch="///" if kind == 1 else None))
        ax.text(-.6, y+.48, n, ha="right", va="center", fontsize=10)
        ax.text(1+e+m+.6, y+.48, f"{e} exponent, {m} fraction", va="center", fontsize=9.3, color=GRAY)
    ax.add_patch(Rectangle((27, 1.15), 1, .7, fc=INK)); ax.text(28.4, 1.5, "sign", va="center", fontsize=9.5)
    ax.add_patch(Rectangle((32, 1.15), 1, .7, fc=ORANGE, hatch="///", ec="white")); ax.text(33.4, 1.5, "exponent (range)", va="center", fontsize=9.5)
    ax.add_patch(Rectangle((27, .15), 1, .7, fc=BLUE)); ax.text(28.4, .5, "fraction (precision)", va="center", fontsize=9.5)
    ax.set_xlim(-7, 47); ax.set_ylim(0, 6); ax.axis("off")
    save(fig, "fig08_number_formats")


# 9. Systolic array ------------------------------------------------------------------------------
def fig_systolic():
    fig, ax = canvas(6.2, 4.3, 78, 58)
    n, t, s, x0, y0 = 4, 3, 10, 30, 36
    for i in range(n):
        for j in range(n):
            busy = 0 <= t-i-j < n
            box(ax, x0+j*s, y0-i*s, 8, 8, f"a{i}{t-i-j}\n×b{t-i-j}{j}" if busy else "", LBLUE if busy else "white", BLUE if busy else GRAY, 7.4)
            if j < n-1: arrow(ax, (x0+j*s+8, y0-i*s+4), (x0+(j+1)*s, y0-i*s+4), BLUE, lw=1)
            if i < n-1: arrow(ax, (x0+j*s+4, y0-i*s), (x0+j*s+4, y0-(i+1)*s+8), ORANGE, lw=1, ls="-")
        wait = [f"a{i}{k}" for k in range(n) if k > t-i][::-1]
        ax.text(x0-4.5, y0-i*s+4, "  ".join(wait), ha="right", va="center", fontsize=9, color=BLUE)
        arrow(ax, (x0-3.6, y0-i*s+4), (x0, y0-i*s+4), BLUE, lw=1.4)
        up = [f"b{k}{i}" for k in range(n) if k > t-i]
        ax.text(x0+i*s+4, y0+12.5, "\n".join(up[::-1]), ha="center", va="bottom", fontsize=9, color=ORANGE, linespacing=1.0)
        arrow(ax, (x0+i*s+4, y0+11.8), (x0+i*s+4, y0+8), ORANGE, lw=1.4)
    ax.text(1, 52, "rows of A\nenter from the left", fontsize=9.4, color=BLUE, va="top")
    ax.text(70, 55, "columns\nof B enter\nfrom above", fontsize=9.4, color=ORANGE, va="top", ha="left")
    ax.set_xlim(0, 84)
    save(fig, "fig09_systolic")


# 10. Yield ------------------------------------------------------------------------------------------
def fig_yield():
    a = np.linspace(20, 858, 200)
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for d0, c, ls in ((.05, BLUE, "-"), (.10, INK, "--"), (.20, ORANGE, "-.")):
        y = [100*M.poisson_yield(v, d0) for v in a]
        ax.plot(a, y, color=c, ls=ls); ax.text(866, y[-1], f"D₀ = {d0:.2f}", color=c, va="center", fontsize=10)
    ax.axvline(858, color=GRAY, lw=1, ls=":"); ax.text(846, 96, "one full\nexposure field", ha="right", va="top", fontsize=9, color=GRAY)
    y200, y800 = (100*M.poisson_yield(v, .10) for v in (200, 800))
    ax.plot(200, y200, "o", color=INK); ax.annotate(f"200 mm²: {y200:.0f}%", (200, y200), (40, 50), fontsize=9.8, arrowprops=dict(arrowstyle="-", color=GRAY, lw=1))
    ax.plot(800, y800, "s", color=INK); ax.text(790, y800-9, f"800 mm²: {y800:.0f}%", fontsize=9.8, ha="right")
    ax.set_xlim(0, 860); ax.set_ylim(0, 100); ax.set_xlabel("die area (mm²)"); ax.set_ylabel("defect-free dies (%)")
    save(fig, "fig10_yield")


# 11. Package cross-section -----------------------------------------------------------------------------
def fig_package():
    fig, ax = canvas(6.7, 3.2, 134, 62)
    box(ax, 4, 6, 126, 8, "Package substrate", LGRAY)
    box(ax, 10, 20, 114, 7, "Interposer or silicon bridges: very fine wiring", LBLUE, BLUE)
    for x in np.arange(8, 128, 8): ax.add_patch(plt.Circle((x+2, 3), 2.2, fc=GRAY, ec=INK, lw=.6))
    for x in np.arange(13, 122, 6): ax.add_patch(plt.Circle((x, 17), 1.6, fc=GRAY, ec=INK, lw=.6))
    for x in np.arange(12, 123, 2.6): ax.plot([x, x], [27, 30], color=INK, lw=1)
    for x0 in (12, 104):
        box(ax, x0, 30, 18, 4.4, "logic base", ORANGE, ORANGE, 7.8); ax.texts[-1].set_color("white")
        for k in range(8): box(ax, x0, 34.4+k*2.3, 18, 2.3, "", LORANGE, ORANGE, lw=.8)
        ax.text(x0+9, 54, "HBM stack", ha="center", fontsize=9.6)
    for x0 in (36, 68):
        box(ax, x0, 30, 30, 5.5, "cache + I/O die", LGRAY, INK, 8.6)
        box(ax, x0, 36.5, 14.5, 6, "compute", LBLUE, BLUE, 8.6); box(ax, x0+15.5, 36.5, 14.5, 6, "compute", LBLUE, BLUE, 8.6)
    ax.text(67, 47, "compute dies stacked on base dies", ha="center", fontsize=9.6)
    save(fig, "fig11_package")


# 12. Toy results -------------------------------------------------------------------------------------------
def fig_toy():
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.1), gridspec_kw={"wspace": .38})
    sl = [1, 2, 4, 8, 16, 32, 64]
    cy = [Core(Config(warp_slots=k)).run(K.vecadd(1024), 1024, np.ones(3072)).cycles for k in sl]
    axs[0].loglog(sl, cy, "o-", color=BLUE, base=2)
    axs[0].set_yscale("log", base=10)
    axs[0].plot(sl, [cy[0]/k for k in sl], color=GRAY, ls=":", lw=1.4); axs[0].text(12, 900, "perfect\nscaling", fontsize=9, color=GRAY, ha="right")
    axs[0].axhline(768, color=ORANGE, ls="--", lw=1.6); axs[0].text(1, 560, "DRAM limit: 768 cycles", fontsize=9, color=ORANGE)
    axs[0].set_xticks(sl, sl); axs[0].minorticks_off(); axs[0].set_ylim(300, 40000)
    axs[0].set_xlabel("warps resident"); axs[0].set_ylabel("cycles, vector add")
    runs = [1, 2, 4, 8, 16]
    st = [Core().run(K.branchy(r), 1024, np.ones(1024)).lane_use*100 for r in runs]
    for i, v in enumerate(st):
        axs[1].bar(i, v, color=ORANGE if v < 80 else BLUE, hatch="///" if v < 80 else None, ec="white", width=.72)
        axs[1].text(i, v+2, f"{v:.0f}%", ha="center", fontsize=9.5)
    axs[1].set_xticks(range(5), runs); axs[1].set_ylim(0, 112)
    axs[1].set_xlabel("same-way threads in a row"); axs[1].set_ylabel("lanes doing work (%)")
    save(fig, "fig12_toy_results")


# 13. Measured on an Apple M5 Max ----------------------------------------------------------------------------
def fig_metal():
    txt = (HERE.parent / "code/metal/results.txt").read_text()
    sec = {k.split(":")[0].split(" ")[0]: v for k, v in re.findall(r"== (.*?)\n(.*?)(?=\n==|\Z)", txt, re.S)}
    fig, axs = plt.subplots(2, 2, figsize=(6.9, 5.4), gridspec_kw={"wspace": .38, "hspace": .5})
    ax = axs[0, 0]
    d = re.findall(r"run ([\w ]+?)\tmedian ([\d.]+)", sec["divergence"])
    base = float(d[-1][1]); v = [float(b)/base for _, b in d]
    for i, y in enumerate(v):
        ax.bar(i, y, color=ORANGE if y > 1.5 else BLUE, hatch="///" if y > 1.5 else None, ec="white", width=.74)
    ax.set_xticks(range(len(d)), [a.replace("all same", "all") for a, _ in d], fontsize=9)
    ax.set_xlabel("run of same-way threads"); ax.set_ylabel("time vs. no divergence"); ax.set_ylim(0, 2.4)
    ax = axs[0, 1]
    d = [(int(a), float(b)) for a, b in re.findall(r"stride (\d+)\tmedian .*?useful (\d+)", sec["stride"])]
    ax.loglog(*zip(*d), "s-", color=BLUE); ax.set_xscale("log", base=2)
    ax.set_xticks([a for a, _ in d], [a*4 for a, _ in d]); ax.set_yticks([50, 100, 200, 400], [50, 100, 200, 400]); ax.minorticks_off()
    ax.set_xlabel("bytes between neighbors"); ax.set_ylabel("useful GB/s")
    ax = axs[1, 0]
    d = [(int(a)*1024, float(b)) for a, b in re.findall(r"(\d+) KB\tmedian (\d+)", sec["latency"])]
    ax.semilogx(*zip(*d), "o-", color=BLUE, base=2)
    ax.set_xticks([2**13, 2**17, 2**21, 2**25, 2**29], ["8K", "128K", "2M", "32M", "512M"]); ax.set_ylim(0, None)
    ax.set_xlabel("working set (bytes)"); ax.set_ylabel("ns per dependent load")
    ax = axs[1, 1]
    d = [(float(a), float(b)*1000) for a, b in re.findall(r"flops/byte ([\d.]+)\tmedian .*?\t([\d.]+) TFLOPS", sec["roofline"])]
    ax.loglog(*zip(*d), "^-", color=ORANGE); ax.set_xlabel("flops per byte"); ax.set_ylabel("GFLOPS"); ax.minorticks_off()
    for a, l in zip(axs.flat, "ABCD"): a.set_title(l, loc="left", weight="bold", fontsize=11)
    save(fig, "fig13_m5max_results")


if __name__ == "__main__":
    for f in (fig_timeline, fig_mask, fig_core, fig_roofline, fig_raster, fig_tiles, fig_bvh, fig_formats,
              fig_systolic, fig_yield, fig_package, fig_toy, fig_metal):
        f()
