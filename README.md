# CREST experimental figure reproduction

CREST identifies rare cell populations. This repository reproduces Figures 2–8 and Supplementary Figures S1–S4 from the November 28, 2026 manuscript. The workflow redraws **11 figures across 17 pages** from frozen predictions, partitions, coordinates, statistics, and workbooks.

## Start here

| Resource | Use it to |
|---|---|
| [Figure 7 spatial tutorial](tutorial/README.md) | Learn how to join frozen Xenium coordinates, annotations, and predictions, then draw and check a spatial figure. |
| [Accepted figure PDFs](publication/figures/README.md) | Browse the 11 archived PDFs and their comparison records. |
| [Verified reproduction bundle](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08) | Download the frozen inputs, archive checksum, and restore receipt with repository access. |

![Figure 7 whole-section tutorial preview](tutorial/example_output/f7_whole_section.png)

## Reproduce one figure

Use the compatible Linux runtime described below and point the launcher at the available copy of the frozen inputs. The values in this example are placeholders for directories on your server. The data root is the directory against which paths in [the frozen input manifest](config/frozen_inputs.tsv) resolve.

```bash
export CREST_DATA_ROOT="/path/to/frozen-inputs"
export CREST_ENV_PREFIX="/path/to/python-environment"
export CREST_OUTPUT_ROOT="/path/to/replay-output"

./crest show F7
./crest check F7
./crest verify F7
```

A successful verification writes the Figure 7 PDF, a run log, the file-access trace, and a `validation.json` receipt to a new `crest_run_*` directory. The receipt reports `PASS` and records which locked files the renderer opened. The Figure 7 tutorial works through a smaller example using the same frozen results.

## Reproduce all experimental figures

```bash
./crest list
./crest check
./crest verify
```

| Command | Purpose |
|---|---|
| `./crest list` | List all 11 experimental figures and their entry points. |
| `./crest show F3` | Show the script, figure references, input paths, and SHA-256 for Figure 3. |
| `./crest env` | Report the active libraries, fonts, and system tools. |
| `./crest check [FIGURE ...]` | Verify the repository manifest, the environment, and the selected frozen inputs. |
| `./crest draw [FIGURE ...]` | Redraw the selected figures from existing results. Omitting figure identifiers selects all 11. |
| `./crest verify [FIGURE ...]` | Redraw, check the recorded file reads and frozen fingerprints, and compare the PDFs with the accepted redraws. |

For example, `./crest verify F2 S4` redraws Figure 2 and Supplementary Figure S4. Verification first compares PDF page objects and graphics streams. It compares rendered pixels when those PDF structures differ. The manuscript PDF fingerprints are checked separately, and Figure 3 includes a verified independent redraw of panel b.

### Use the verified bundle

On the server, download the archive and matching `.sha256` file from [the private Release](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08). Run the following in the download directory before extracting the archive.

```bash
sha256sum -c CREST_experimental_reproduction_20261208.tar.gz.sha256
```

The published bundle contains the verified Git snapshot, 307 locked frozen files, and figure comparison records. Its `payload/` directory preserves paths relative to the data root. The archive's `README.md` and `restore_verify.sh` document the previously validated restore on the original, already configured Linux environment. The restore receipt records all 11 figures and zero reads from the original experiment data. Set `CREST_DATA_ROOT` to the extracted `payload/` while using the compatible installed runtime. The repository includes a read-only path adapter for immutable renderer snapshots that expect the original archive layout. Compile it on Linux and load it only for the renderer:

```bash
archive_root="/path/to/extracted/CREST_experimental_reproduction_20261208"
export CREST_DATA_ROOT="$archive_root/payload"
mkdir -p "$CREST_OUTPUT_ROOT"
export CREST_RELOCATION_LIBRARY="$CREST_OUTPUT_ROOT/crest-relocate.so"
cc -O2 -shared -fPIC -o "$CREST_RELOCATION_LIBRARY" support/relocate.c -ldl
export CREST_LEGACY_DATA_ROOT="$(sed -n 's/^static const char source\[\] = "\([^"]*\)";$/\1/p' "$archive_root/support/relocate.c")"
./crest verify
```

The original preprocessing snapshots and historical checks are indexed in the [archived Git snapshot](https://github.com/wjhmath/CREST/tree/reproduction-2026-12-08). The current figure entry points and method sources live in this checkout.

## Runtime requirements

The verified runtime used Python 3.9.23, Matplotlib 3.9.4, NumPy 1.24.4, pandas 2.3.1, SciPy 1.13.1, openpyxl 3.1.5, PyMuPDF 1.24.14, and Pillow 11.3.0. The launcher uses the Python environment identified by `CREST_ENV_PREFIX` or the active Python environment. Run `./crest env` to inspect the dependencies actually loaded.

Rendering uses the Agg backend and single-threaded numerical libraries. Verification requires Git, Poppler and `strace`, along with Liberation Sans and DejaVu Sans matching the recorded font fingerprints. The checked package, tool, and font details are in the [environment manifest](config/environment.json). The Figure 6 export uses the manuscript's recorded Asia/Shanghai time zone.

## Figure and input index

The [figure catalog](config/experimental_figures.tsv) gives the replay entry and manuscript pages. The [frozen input manifest](config/frozen_inputs.tsv) records the relative paths and SHA-256 of files read during replay. The [upstream result index](config/upstream_results.tsv) traces predictions, coordinates, and statistics to their saved outputs.

| Figure | Frozen inputs and replay scope |
|---|---|
| [F2](figures/F2/README.md) | Verified MAIN6 prediction workbook, including six zero scores for two empty predictions in panel b. |
| [F3](figures/F3/README.md) | FINAL20 metrics, frozen retina UMAP coordinates, and per-cell calls. The accepted figure uses the checked historical panel b layer. The independent version draws panel b from the saved coordinates and calls. |
| [F4](figures/F4/README.md) | Pancreas v3 coordinates and expression matrix, v4 beta-cell scores, and pathway tables. |
| [F5](figures/F5/README.md) | Kidney injury, external RNA, and Xenium v7 input manifest, with saved t-SNE coordinates, calibration, and neighborhood results. |
| [F6](figures/F6/README.md) | Frozen v13 proteomics results and v14 rendering code. |
| [F7](figures/F7/README.md) | Mouse brain Xenium v13/v15 tables, saved coordinates and ROI boundaries, and aligned historical calls. |
| [F8](figures/F8/README.md) | Melanoma v18–v21 upstream inputs, frozen cell and clone tables, and the verified v22 renderer. |
| [S1](figures/S1/README.md) | FINAL20 summary worksheets, per-method denominators, and shared-setting partition results. |
| [S2](figures/S2/README.md) | Frozen atlas matrix, seven-page order, and manuscript worksheets. |
| [S3](figures/S3/README.md) | 45 archived ablation scores, paired by dataset and summarized into ten bars. |
| [S4](figures/S4/README.md) | 270 matched Leiden and CREST scores for eight panels, checked against the manuscript workbook and 84 vector data objects. |

The repository provides the historical layout scripts for F2, F3, S1, and S2. Figure replays also use saved plotting code and result files identified by the input manifest. The bundle preserves the source checks and early simulation-wrapper evidence. Figure 2 uses the frozen simulation outputs, and S4 uses a reconstructed eight-panel rendering entry.
