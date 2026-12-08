# CREST

CREST identifies rare cell populations in single-cell expression data and reports cluster assignments and rare-cell calls. This repository contains the Python method, a worked spatial example, and the workflow for reproducing 11 experimental figures from the November 28, 2026 manuscript.

| Goal | Start here | Result |
| --- | --- | --- |
| Apply CREST to a new expression matrix | [Method guide](docs/method.md) | Input preflight, or cluster assignments and rare-cell calls from a method run |
| Explore the Figure 7 Xenium example | [Tutorial](tutorial/README.md) | A worked notebook, two plots, two tables, and a validation record |
| Reproduce and verify the paper figures | [Paper replay guide](paper/README.md) | The selected figure PDFs, source-data links, and a validation record |

![Figure 7 whole-section tutorial preview](tutorial/example_output/f7_whole_section.png)

## Start with the tutorial

Open the [executed notebook](tutorial/figure_07_spatial.ipynb) or the [standalone HTML](tutorial/figure_07_spatial.html) to see the workflow and outputs. The [tutorial instructions](tutorial/README.md) give the three input files and show how to reproduce the plotted cluster counts.

## Set up CREST

Choose a Python environment using the [environment guide](docs/environment.md). The [method guide](docs/method.md) documents the AnnData input, CUDA run parameters, and output schema. The method command checks its input before a run using the following entry point.

```bash
PYTHONPATH="$PWD/src" python -m crest --check-input --input /path/to/counts.h5ad
```

This preflight reads and validates the input. A full method run is a separate command that fits the model and writes predictions.

## Verify the paper

Use the [replay guide](paper/README.md) to set the data and output roots. The replay uses frozen predictions, partitions, coordinates, statistics, and source tables. It records the input checksums and compares the rendered PDFs with the [accepted figures](paper/reference/). See the [availability statements](paper/availability.md) for the archive and source-data information.
