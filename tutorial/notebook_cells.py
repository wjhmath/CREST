# %% [markdown]
# CREST Figure 7 tutorial | Locate rare-cell clusters in mouse brain tissue
#
# This tutorial follows Figure 7 using one Xenium mouse brain section. It maps
# saved CREST clusters C25 and C27 onto measured cell centroids and compares
# them with stored Allen computational reference labels. The same modules
# run from the terminal and in the notebook.
#
# The study snapshot contains the cluster assignments for seed 42.

# %% [markdown]
## 1. Set the data and output locations
#
# Start Jupyter from the repository root or the tutorial directory using a
# Python environment with NumPy, pandas and Matplotlib. Set these variables
# before starting the kernel. Use the directory that matches the relative
# paths in the frozen-input manifest.
#
# ```bash
# export CREST_DATA_ROOT=/path/to/restored/frozen-data
# export CREST_TUTORIAL_OUTPUT=/path/to/tutorial-output
# ```

# %%
import os
from pathlib import Path
import sys

tutorial = Path.cwd()
if not (tutorial / "crest_spatial").is_dir():
    tutorial = tutorial / "tutorial"
if not (tutorial / "crest_spatial").is_dir():
    raise RuntimeError("Start Jupyter from the repository root or tutorial directory.")
sys.path.insert(0, str(tutorial))
data_location = os.environ.get("CREST_DATA_ROOT", "")
output_location = os.environ.get("CREST_TUTORIAL_OUTPUT", "")
if not data_location.strip() or not output_location.strip():
    raise ValueError("Set CREST_DATA_ROOT and CREST_TUTORIAL_OUTPUT before launching Jupyter.")
data_root = Path(data_location).expanduser()
output = Path(output_location).expanduser()

# %% [markdown]
## 2. Load and verify the frozen inputs
#
# The input module verifies the SHA-256 of the saved coordinate and cluster
# table, the Allen reference table and the window geometry. It reads only
# the columns used in this example.

# %%
from crest_spatial.inputs import load_frozen_inputs

inputs = load_frozen_inputs(data_root)
for entry in inputs.verified.values():
    print(f"SHA-256 OK: {entry['file']}")

# %% [markdown]
## 3. Join the tables and check the counts
#
# Align the two tables by cell identifier using a one-to-one join.
# A reference label is highlighted when its stored support score is at least
# 0.8. Compare its count with the count from each CREST cluster and with the
# count of cells that meet both conditions.

# %%
from crest_spatial.analysis import align_cells, summarize_clusters, summarize_regions

cells = align_cells(inputs)
clusters = summarize_clusters(cells)
regions = summarize_regions(cells, clusters, inputs.rois)
print(f"{len(cells):,} cells in {cells['cluster42'].nunique()} saved clusters")
print(clusters.counts.to_string(index=False))

# %% [markdown]
## 4. Plot both clusters across the tissue
#
# Both panels use the same micrometer scale and aspect ratio. The vertical
# axis increases downward to follow Xenium image coordinates. Gray points
# show the tissue background. The dashed boxes mark the saved windows.

# %%
from IPython.display import Image, display
from crest_spatial.plots import render_regions, render_whole_section
from crest_spatial.results import ROI_CENTROIDS, WHOLE_SECTION, begin_output, write_results

begin_output(output)
whole_plot = render_whole_section(cells, clusters, regions, output / WHOLE_SECTION)
display(Image(filename=str(whole_plot)))

# %% [markdown]
## 5. Examine the saved 600 µm windows
#
# Center each window on its frozen geometry, using inclusive coordinate
# bounds. The count table reports all cells inside each window and the
# subset assigned to the corresponding CREST cluster.

# %%
print(regions.counts.to_string(index=False))
begin_output(output)
roi_plot = render_regions(cells, clusters, regions, output / ROI_CENTROIDS)
display(Image(filename=str(roi_plot)))

# %% [markdown]
## 6. Save the checks and compare them with Figure 7
#
# The full section contains 468 C25 cells and 153 C27 cells. The corresponding
# windows contain 125 and 141 target cells. The stored validation record
# identifies the frozen input files by filename and SHA-256.
#
# From the repository root in the configured replay environment, run the full
# Figure 7 verification to compare the eight manuscript panels. Those panels
# include measured cell and nucleus outlines. This tutorial uses centroids.
#
# ```bash
# ./crest --data-root /path/to/frozen-data --output-root /path/to/replay-output verify F7
# ```
#
# The walkthrough structure follows the [DeepST spatial visualization tutorial](https://deepst-tutorials.readthedocs.io/en/latest/Tutorial%202_scRNA%20and%20ST%20data%20integration.html#Visualization-of-single-cell-data-distribution-in-ST-tissue).

# %%
report = write_results(output, inputs, cells, clusters, regions)
print(f"PASS: {report.name}")
