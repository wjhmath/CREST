# Reproduce the CREST paper figures

This workflow redraws Figures 2–8 and Supplementary Figures S1–S4 from frozen inputs. The [accepted PDFs](reference/) cover 11 figures and 17 pages.

## Reproduce one figure

Use the compatible Linux runtime described below and point the launcher at the available copy of the frozen inputs. The values in this example are placeholders for directories on your server. The data root is the directory against which paths in [the frozen input manifest](manifests/frozen_inputs.tsv) resolve.

```bash
checkout="/path/to/crest-checkout"
export CREST_ENV_PREFIX="/path/to/python-environment"

"$checkout/crest" show F7
"$checkout/crest" --data-root /path/to/frozen-inputs \
  --output-root /path/to/replay-output verify F7
```

The data and output flags override the corresponding environment variables, `CREST_DATA_ROOT` and `CREST_OUTPUT_ROOT`. Their defaults are `frozen-data/` and `outputs/` under the checkout. Launch the command from any working directory.

A successful verification writes the Figure 7 PDF, a run log, the file-access trace, and a `validation.json` receipt to a new `crest_run_*` directory. The receipt reports `PASS` and records which locked files the renderer opened. The Figure 7 tutorial works through a smaller example using the same frozen results.

## Reproduce all experimental figures

```bash
export CREST_DATA_ROOT="/path/to/frozen-inputs"
export CREST_OUTPUT_ROOT="/path/to/replay-output"

"$checkout/crest" list
"$checkout/crest" check
"$checkout/crest" verify
```

| Command | Purpose |
|---|---|
| `./crest list` | List all 11 experimental figures and their entry points. |
| `./crest show F3` | Show the script, figure references, input paths, and SHA-256 for Figure 3. |
| `./crest env` | Report the active libraries, fonts, and system tools. |
| `./crest check [FIGURE ...]` | Verify the repository manifest, the environment, and the selected frozen inputs. |
| `./crest draw [FIGURE ...]` | Redraw the selected figures from existing results. Omitting figure identifiers selects all 11. |
| `./crest verify [FIGURE ...]` | Redraw, check the recorded file reads and frozen fingerprints, and compare the PDFs with the accepted redraws. |

For example, `./crest verify F2 S4` redraws Figure 2 and Supplementary Figure S4.

A `verify` run checks the repository and frozen manifests, compares the measured
runtime with the recorded environment, and checks that the renderer's recorded
frozen file reads are listed in the figure's manifest. The new PDF passes if its
page objects and graphics streams match the accepted redraw or if every
rendered page has an identical 144 dpi pixel SHA-256. The original manuscript
PDF fingerprint is checked separately. Figure 3 also verifies the independent
redraw of panel b. See `validation.json` in the new `crest_run_*` directory for
the checked pages and which comparison passed. The
[reference evidence](reference/verification/) documents the earlier
manuscript-to-accepted-redraw comparison. The [source-data index](source-data.md)
connects the 11 figures to their manuscript worksheets and frozen tables.

## Restore the frozen bundle on Linux

Obtain the archive and matching `.sha256` file from
[the existing private release](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08)
using the project access supplied for review. The release contains the original
verified Git snapshot. Use the current checkout to run the organized workflow.
The archive's `README.md` and `restore_verify.sh` document the original restore.

Replace the four directory placeholders below with the actual checkout,
download, restore, and output locations. Set `CREST_ENV_PREFIX` to the
compatible Python environment. The read-only adapter redirects frozen code's
archived paths to the extracted `payload/`. The original aliases come from
the bundle and are passed only to the verification command.

```bash
(
  set -eu
  checkout="/path/to/crest-checkout"
  downloads="/path/to/download-directory"
  restore_dir="/path/to/bundle-restore"
  output_dir="/path/to/replay-output"
  export CREST_ENV_PREFIX="/path/to/python-environment"

  archive=CREST_experimental_reproduction_20261208.tar.gz
  cd "$downloads"
  sha256sum -c "$archive.sha256"
  mkdir -p "$restore_dir" "$output_dir"
  tar -xzf "$archive" -C "$restore_dir"
  archive_root="$restore_dir/${archive%.tar.gz}"

  relocation_library="$output_dir/crest-relocate.so"
  cc -O2 -shared -fPIC -o "$relocation_library" "$checkout/paper/support/relocate.c" -ldl
  legacy_data_root="$(sed -n 's/^static const char source\[\] = "\([^"]*\)";$/\1/p' "$archive_root/support/relocate.c")"
  test -n "$legacy_data_root"

  CREST_RELOCATION_LIBRARY="$relocation_library" \
  CREST_LEGACY_DATA_ROOT="$legacy_data_root" \
    "$checkout/crest" verify --data-root "$archive_root/payload" --output-root "$output_dir"
)
```

The acceptance run of the organized checkout through this restored-input
route verified all 11 figures across 17 pages. It checked 307 distinct frozen
file hashes and found zero physical reads from the original experiment tree.
The archive's restore receipt and the runtime's `validation.json` apply to
their individually recorded commits.

The original preprocessing snapshots and historical checks are indexed in the
[archived Git snapshot](https://github.com/wjhmath/CREST/tree/reproduction-2026-12-08).

## Runtime requirements

The verified runtime used Python 3.9.23, Matplotlib 3.9.4, NumPy 1.24.4, pandas 2.3.1, SciPy 1.13.1, openpyxl 3.1.5, PyMuPDF 1.24.14, and Pillow 11.3.0. The launcher uses the Python environment identified by `CREST_ENV_PREFIX` or the active Python environment. Run `./crest env` to inspect the dependencies actually loaded.

Rendering uses the Agg backend and single-threaded numerical libraries. Verification requires Git, Poppler and `strace`, along with Liberation Sans and DejaVu Sans matching the recorded font fingerprints. The checked package, tool, and font details are in the [environment manifest](manifests/environment.json). The Figure 6 export uses the manuscript's recorded Asia/Shanghai time zone.

## Figure and input index

See the [source-data index](source-data.md) for the manuscript worksheet and frozen table mapping, and the [availability drafts](availability.md) for repository and accession information.

The [figure catalog](manifests/figures.tsv) gives the replay entry and manuscript pages. The [frozen input manifest](manifests/frozen_inputs.tsv) records the relative paths and SHA-256 of files read during replay. The [upstream result index](manifests/upstream_results.tsv) traces predictions, coordinates, and statistics to their saved outputs.

| Figure | Frozen inputs and replay scope |
|---|---|
| [F2](notes/figure_02_simulation.md) | Verified MAIN6 prediction workbook, including six zero scores for two empty predictions in panel b. |
| [F3](notes/figure_03_real_benchmarks.md) | FINAL20 metrics, frozen retina UMAP coordinates, and per-cell calls. The accepted figure uses the checked historical panel b layer. The independent version draws panel b from the saved coordinates and calls. |
| [F4](notes/figure_04_pancreas.md) | Pancreas v3 coordinates and expression matrix, v4 beta-cell scores, and pathway tables. |
| [F5](notes/figure_05_kidney.md) | Kidney injury, external RNA, and Xenium v7 input manifest, with saved t-SNE coordinates, calibration, and neighborhood results. |
| [F6](notes/figure_06_proteomics.md) | Frozen v13 proteomics results and v14 rendering code. |
| [F7](notes/figure_07_spatial.md) | Mouse brain Xenium v13/v15 tables, saved coordinates and ROI boundaries, and aligned historical calls. |
| [F8](notes/figure_08_clonal_fate.md) | Melanoma v18–v21 upstream inputs, frozen cell and clone tables, and the verified v22 renderer. |
| [S1](notes/supplementary_01_real_benchmarks.md) | FINAL20 summary worksheets, per-method denominators, and shared-setting partition results. |
| [S2](notes/supplementary_02_rare_cell_atlas.md) | Frozen atlas matrix, seven-page order, and manuscript worksheets. |
| [S3](notes/supplementary_03_ablation.md) | 45 archived ablation scores, paired by dataset and summarized into ten bars. |
| [S4](notes/supplementary_04_leiden_resolution.md) | 270 matched Leiden and CREST scores for eight panels, checked against the manuscript workbook and 84 vector data objects. |

The [layout helpers](layouts/) are used by F2, F3, S1, and S2. The figure catalog records how each renderer receives its output path. Figure replays also use saved plotting code and result files identified by the input manifest. The bundle preserves the source checks and early simulation-wrapper evidence. Figure 2 uses the frozen simulation outputs, and S4 uses a reconstructed eight-panel rendering entry.
