# The "Pro Enough" Guide to Modern GPU Design: notes for AI agents

This repo is one free guide in the Pro Enough series by Sam Posten (ProEnough LLC), licensed CC BY-SA 4.0. It's public and open to pull requests. These notes are for any AI agent working on it, whether a contributor's or the maintainer's.

## The one file you edit

`pro-enough-gpu-design-guide.md` is the source. The `.html` and `.pdf` are generated from it after a merge: **never edit or commit them by hand.** Don't touch `README.md`, `LICENSE` or `.github/` either.

If the repo has `figures/make_figures.py`, figures are generated too. A figure fix changes only that script, never the image files.

## Sending a fix

- **One fix per PR,** on its own branch from the latest `main`, for example `fix/s12-boil-time`. Title it `§N: <what changed>`.
- **Every factual change needs a source:** link the official page and point to the specific line. Prefer primary sources (standards bodies, official docs, specs, government agencies) over blogs and forums. No source, no PR.
- In the PR body, say what was wrong (quote it), what it says now, the source, and the category: safety, fact, outdated, consistency, structure or clarity.
- **Fix every occurrence:** if a number also appears in the cheat sheet (Appendix A) or another section, fix them all in the same PR. A new term goes in the glossary (Appendix B).
- **Keep the voice and format:** friendly, plain English, no emoji. Keep the existing Markdown: callouts like `> [!NOTE]`, `> **Try It Yourself (N mins):**` boxes, tables, `### N.` section numbering. Write a literal dollar sign in prose as `\$`, because the build treats `$...$` as math.
- **Out of scope for PRs:** style rewrites, reorganizing, new topics, trimming for length, matters of taste. Open an issue (Suggestion) for those instead.
- Use placeholder data only (`example.com`, documentation IP ranges, obviously fake keys). Original words only: paraphrase, don't paste.

## Maintainer only (Sam's Mac)

- Merge only with Sam's OK. For a batch of review PRs, Sam's rule is: verify each claim against its source, merge the ones that hold up, comment on the rest, and send Sam only the disagreements.
- After merging: if a figure changed, first run `uv run --no-project --with numpy --with matplotlib --with scipy --with sympy --with schemdraw --with pandas --with statsmodels python figures/make_figures.py`. Then rebuild with `~/Claude/pe-guides-kit/.venv/bin/python ~/Claude/pe-guides-kit/build_guide.py pro-enough-gpu-design-guide.md` (it needs an unsandboxed shell, since it runs headless Chromium). Then commit the `.html` and `.pdf`, push, and run `make_pe_page.py` and push `proenough-site`, so proenough.com/guides serves the new PDF. Pushing `proenough-site` publishes, so do it only as part of a release Sam asked for.
- Word-count targets are guidance; up to about 25% over is fine.
