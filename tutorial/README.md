# CREST Figure 7 tutorial | Locate rare-cell clusters in tissue

Map the saved Xenium mouse brain clusters C25 and C27 onto 62,455 measured
cell centroids. Compare the saved CREST assignments with Allen computational
reference annotations across the full tissue and within two 600 µm windows.

| Start here | What it contains |
| --- | --- |
| [Executed notebook](figure_07_spatial.ipynb) | Six steps with code, counts and both plots |
| [Standalone HTML](figure_07_spatial.html) | The walkthrough and plots in an HTML document |
| [Example outputs](example_output/) | Two PNGs, two CSVs and a validation record |
| [Accepted Figure 7 PDF](../paper/reference/F7.pdf) | The complete eight-panel manuscript figure |

## Prepare the three frozen inputs

Use the existing [CREST replay archive](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08)
on your compute host. The commands below extract three files, totaling 2,280,140 bytes.
Use a fresh input directory and keep the paths under that directory as extracted.

```bash
archive="/path/to/CREST_experimental_reproduction_20261208.tar.gz"
data_root="/path/to/figure-07-inputs"
mkdir -p "$data_root"

bundle="CREST_experimental_reproduction_20261208/payload"
figure="$bundle/RARECELL/scRareCell/paper_figures/Figure7_spatial"
sample="XeniumPrime5K_MouseBrain_XOA300"
run="$figure/figures/$sample/spatial_story_v13/run_3b18efbf15b6"
reference="$figure/analysis/$sample/allen_reference_v9"

tar -xzf "$archive" -C "$data_root" --strip-components=2 \
  "$run/ALL_CELL_DISPLAY.csv.gz" \
  "$reference/ALLEN_COMPUTATIONAL_REFERENCE.csv.gz" \
  "$run/ROI_GEOMETRY.json"
```

The tutorial checks these SHA-256 digests before loading the files. The paths
are relative to `data_root` and are recorded in the
[frozen-input manifest](../paper/manifests/frozen_inputs.tsv).

| Input path relative to `data_root` | Purpose | SHA-256 |
| --- | --- | --- |
| `RARECELL/scRareCell/paper_figures/Figure7_spatial/figures/XeniumPrime5K_MouseBrain_XOA300/spatial_story_v13/run_3b18efbf15b6/ALL_CELL_DISPLAY.csv.gz` | Centroid coordinates and saved CREST clusters | `1d30b0bc06c49af03f09e2cdbedc301607f5f599150b58a67599fe13c7ceafd0` |
| `RARECELL/scRareCell/paper_figures/Figure7_spatial/analysis/XeniumPrime5K_MouseBrain_XOA300/allen_reference_v9/ALLEN_COMPUTATIONAL_REFERENCE.csv.gz` | Allen reference labels and support scores | `8a7a0a444955e51bbd624eb5932c8ff1d3d5cba5e30c0799ead37b6c91651de8` |
| `RARECELL/scRareCell/paper_figures/Figure7_spatial/figures/XeniumPrime5K_MouseBrain_XOA300/spatial_story_v13/run_3b18efbf15b6/ROI_GEOMETRY.json` | Saved window centers and target cell counts | `db39c97ad8a8dd4216eb5c4ea7ae4c8ed180896e6f6d3b5d0ddab2b3574f269e` |

## Run from the command line

Activate the [tutorial Python environment](../docs/environment.md#figure-7-tutorial-and-paper-replay)
with NumPy, pandas, Matplotlib and Liberation Sans. Set `repo` to the checkout
and choose where to write the output. The script path works from any directory.

```bash
repo="/path/to/CREST"
output="/path/to/figure-07-output"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -I -B "$repo/tutorial/run_spatial.py" --data-root "$data_root" --output "$output"
```

## Run the notebook

Set the checkout path, the extracted input directory and the output directory
in the shell that launches Jupyter.

```bash
repo="/path/to/CREST"
export CREST_DATA_ROOT="/path/to/figure-07-inputs"
export CREST_TUTORIAL_OUTPUT="/path/to/figure-07-output"
cd "$repo"
```

Start your Jupyter Notebook or JupyterLab frontend from this shell. Open
`tutorial/figure_07_spatial.ipynb`, select a kernel backed by the same replay
Python environment, then run the six code cells in order.

## Check the outputs

| File | What to look for |
| --- | --- |
| `f7_whole_section.png` | Two panels showing the saved C25 and C27 cells and supported Allen labels. Dashed boxes mark the zoom windows. |
| `f7_roi_centroids.png` | The two saved 600 µm windows, with total cell and target cluster counts in the panel titles. |
| `f7_overlap_counts.csv` | Whole-section CREST, Allen and overlap counts for both clusters. |
| `f7_roi_counts.csv` | Both window dimensions, total cells and target cells for C25 and C27. |
| `tutorial_validation.json` | `PASS`, 62,455 input cells, 29 saved clusters and the three verified input hashes. The report shows `IN_PROGRESS` while the outputs are being written. |

| Cluster | CREST cells across the section | Allen highlighted cells | Overlap | Target cells in window | All cells in window |
| --- | ---: | ---: | ---: | ---: | ---: |
| C25 | 468 | 384 | 379 | 125 | 1,012 |
| C27 | 153 | 134 | 133 | 141 | 1,268 |

Three runs on the validation compute host took 2.29–4.04 seconds each, with
peak resident memory around 117.4 MiB. The
[validation record](verification.json) gives the measurements for the Python
command, including input checks, plotting and output writing.

## Follow the code

- [inputs.py](crest_spatial/inputs.py) verifies and loads the frozen files.
- [analysis.py](crest_spatial/analysis.py) aligns cell identifiers and checks
  the cluster and window counts.
- [plots.py](crest_spatial/plots.py) draws the full section and the window views.
- [results.py](crest_spatial/results.py) writes the count tables and the
  validation record.

The [paper replay instructions](../paper/README.md) cover the complete
eight-panel redraw, including how to prepare the full replay data.

With Jupyter Client and IPython Kernel installed, regenerate the executed
notebook and standalone HTML on the compute host.

```bash
CREST_DATA_ROOT="$data_root" python -I -B "$repo/tutorial/build_tutorial.py"
```
