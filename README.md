# GPUDesignPE — The "Pro Enough" Guide to Modern GPU Design

A friendly, practical, zero-gatekeeping guide to how GPUs are built and why: shader cores, memory, graphics and AI hardware, and the manufacturing behind them, with a toy GPU simulator to run and real measurements to compare it with.

## Files in This Repository

- **[`pro-enough-gpu-design-guide.md`](pro-enough-gpu-design-guide.md)** — Full Markdown source (with Mermaid diagrams, math, tables, and exercises).
- **[`pro-enough-gpu-design-guide.html`](pro-enough-gpu-design-guide.html)** — Standalone, offline, print-ready HTML handout.
- **[`pro-enough-gpu-design-guide.pdf`](pro-enough-gpu-design-guide.pdf)** — Ready-to-share PDF version.
- **[`figures/`](figures/)** — 13 SVG figures and `make_figures.py`, the script that regenerates them.
- **[`code/toygpu/`](code/toygpu/)** — PebbleGPU, a small cycle-by-cycle GPU simulator in Python, with its kernels, tests, experiments and saved results.
- **[`code/metal/`](code/metal/)** — A Swift and Metal benchmark for Macs, with results from an Apple M5 Max.
- **[`code/rtl/`](code/rtl/)** — A small SystemVerilog arbiter and masked ALU, with a formal proof script for Yosys.
- **[`code/models.py`](code/models.py)** — Yield, roofline, number-format and systolic-array calculations.

## What's Inside

1. **Part 1: Why GPUs Exist** — A 90-second history, latency vs. throughput, warps and lanes, divergence, setting up the lab, and reading a spec sheet.
2. **Part 2: Inside the Shader Core** — Core anatomy, schedulers and scoreboards, registers and occupancy, caches, DRAM families, the roofline model, coherence and unified memory.
3. **Part 3: The Specialists** — The graphics pipeline, rasterizers, texture units, tile-based rendering, ray tracing, matrix engines, number formats and neural rendering.
4. **Part 4: Build PebbleGPU, Then Meet a Real One** — A running project: study the simulator, explain its cycle counts for real kernels, then run the same experiments on a Mac GPU.
5. **Part 5: The Whole Chip and Beyond** — Drivers, compilers, programming models, interconnects, power, yield, chiplets, the vendors' published designs, RTL to tape-out, open designs, and a "Something broke, now what?" playbook.
6. **Appendix A:** Cheat Sheet (formulas, vendor vocabulary, number formats, quick diagnosis).
7. **Appendix B:** A–Z Glossary.
8. **Appendix C:** Where to Learn More.
9. **Appendix D:** Answers to the Try It Yourself Problems.

## Build

```bash
~/Claude/pe-guides-kit/.venv/bin/python ~/Claude/pe-guides-kit/build_guide.py pro-enough-gpu-design-guide.md
```

Regenerate the figures with `uv run --no-project --with numpy --with matplotlib python figures/make_figures.py`. Section 5 of the guide shows how to run the code.

## Read It Online

The latest edition of every guide in the series is at **[proenough.com/guides](https://proenough.com/guides/)**.

## Suggest a Change

Corrections and improvements are welcome. [Open an issue](../../issues/new/choose) to flag a mistake, or send a pull request that edits `pro-enough-gpu-design-guide.md` (the HTML and PDF are rebuilt after merging). See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the details.

## License

© 2026 Sam Posten, ProEnough LLC. Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (see [`LICENSE`](LICENSE)). You're free to read, print, share, and adapt it, including for classes and workshops, as long as you credit "Sam Posten, ProEnough LLC (proenough.com)" and share adapted versions under the same license.
