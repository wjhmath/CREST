# CREST tutorials

| Start with | Notebook | Output |
| --- | --- | --- |
| [Human pancreas scRNA-seq](../docs/single-cell-example.md) | [Pancreas](pancreas.ipynb) | Saved rare calls and R3/R12 beta-cell groups on t-SNE |
| [Aorta single-cell proteomics](proteomics.md) | [Proteomics](proteomics.ipynb) | Cluster-by-protein detection and expression dot plot |
| [Mouse brain Xenium](spatial.md) | [Xenium](figure_07_spatial.ipynb) | Rare-cell clusters across a section and two windows |
| [Melanoma clone recovery](clonal_fate.md) | [Clone recovery](clonal_fate.ipynb) | Saved recovery differences across six treatments |

For your own counts, use the [CREST method quickstart](../README.md#run-crest-on-scrna-seq-counts). To redraw the complete benchmark, kidney or supplementary figures, use the [paper workflow](../paper/README.md).

## Set up the CPU environment

From the CREST checkout on your compute host, install the plotting dependencies.

```bash
conda create -n crest-tutorials python=3.9 pip -y
conda activate crest-tutorials
python -m pip install numpy==1.24.4 pandas==2.3.1 matplotlib==3.9.4
```

The notebooks use the same Python functions as their command-line examples. For notebooks, install JupyterLab and IPyKernel in this environment.

```bash
python -m pip install jupyterlab ipykernel
```

Start Jupyter from the checkout or set `CREST_REPO` to the checkout path.

## Provide the frozen inputs

Download the [frozen release archive](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08)
on your compute host. The pancreas, proteomics and clone-recovery workflows read their locked tables directly from the archive. Each also accepts `--data-root` pointing to the extracted `payload/` directory.

For notebooks, set the archive and start Jupyter from the same shell.

```bash
export CREST_TUTORIAL_ARCHIVE="/path/to/CREST_experimental_reproduction_20261208.tar.gz"
jupyter lab
```

Use `CREST_DATA_ROOT` in place of `CREST_TUTORIAL_ARCHIVE` to read extracted inputs. Notebook results are written under `outputs/tutorials/` by default. Set `CREST_TUTORIAL_OUTPUT` to choose a different output directory. The [Xenium walkthrough](spatial.md) gives its own three-file setup and environment for matching the saved spatial figures exactly.
