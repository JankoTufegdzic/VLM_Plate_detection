> Repository layout update: manuscript files now live in `paper/`, configurations and model registries in `configs/`, datasets in `data/`, and experimental outputs in `results/`. Run entry points as `python scripts/<name>.py`. See `README.md` and `docs/layout-migration.json` for exact paths. Earlier filenames below refer to those relocated files.

# CLAUDE.md

See **[AGENTS.md](./AGENTS.md)** — it is the single source of truth for how to work in this
repository (MDPI *Electronics* major revision, round 1).

Short version:

- Edit `v1_major_rev.tex` **in place**; mark every added or rephrased passage as
  `\textcolor{blue}{...}`. Deletions are silent.
- Write the point-by-point answers into
  `Response to reviewer comments - round 1.docx`; every response begins with **`[Accepted]`**.
- Work **one reviewer comment at a time**, only when the user supplies it. Do not pre-empt.
- Never invent a number — every figure must trace to a results file in this repo.
- The manuscript **cannot be compiled here** (`Definitions/` and `figures/` are absent).

Read AGENTS.md fully before the first edit.
