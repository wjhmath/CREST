# Paper Figure Reproduction

This directory contains the scripts and manifests used to reproduce Figures 2–8 and Supplementary Figures S1–S4 of the CREST manuscript from the archived frozen outputs.

## Frozen Reproduction Archive

The frozen inputs, reference PDFs (11 experimental figures, 17 pages), and SHA-256 checksums are distributed via the GitHub Release [`reproduction-2026-12-08`](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08):

- `CREST_experimental_reproduction_20261208.tar.gz` (~593 MiB)
- `CREST_experimental_reproduction_20261208.tar.gz.sha256`
- `CREST_experimental_reproduction_20261208.tar.gz.restore.json`

## Directory Contents

- `renderers/` — Figure-specific plotting scripts for Figures 2–8 and Supplementary Figures S1–S4
- `layouts/` — Shared multi-panel layout helpers
- `manifests/` — Frozen input path, checksum, and environment manifests
- `notes/` — Per-figure reproduction notes
- `source-data.md` — Mapping between manuscript figures and `CREST_Source_Data.xlsx` sheets
- `method-settings.md` — Recorded hyperparameters and dataset roles used in the manuscript
- `availability.md` — Data and code availability reference list

> **Note:** For running CREST on your own datasets, use the main Python API (`from crest import CREST`) or CLI (`crest`) documented in the root [README.md](../README.md) and the standalone notebooks in [`tutorials/`](../tutorials/).
