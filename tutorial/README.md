# CREST Figure 7 tutorial | Locate rare-cell clusters in tissue

Use the frozen Figure 7 Xenium mouse brain result to align saved CREST clusters
with spatial coordinates and Allen reference annotations. The walkthrough
covers 62,455 cells and shows two rare-cell clusters over the full tissue
section and inside saved 600 µm windows.

| Start here | What it contains |
| --- | --- |
| [Executed notebook](figure_07_spatial.ipynb) | Six steps with code, counts and two spatial plots |
| [Standalone HTML](figure_07_spatial.html) | The same walkthrough with embedded outputs |
| [Example outputs](example_output/) | Two plots, two count tables and the validation record |
| [Accepted Figure 7 PDF](../paper/reference/F7.pdf) | The complete experimental figure |

## Run the tutorial

Activate a Python environment with NumPy, pandas and Matplotlib. See the
[verified environment](../paper/manifests/environment.json) for versions and
fonts. For Jupyter, choose a kernel using the same environment. The replay
archive's `payload/` directory contains the files listed in the
[frozen-input manifest](../paper/manifests/frozen_inputs.tsv).

Pass the input and output locations explicitly. Use the full script path when
your current directory is outside the repository.

```bash
python /path/to/CREST/tutorial/run_spatial.py \
  --data-root /path/to/restored/frozen-data \
  --output /path/to/tutorial-output
```

For the notebook, set `CREST_DATA_ROOT` and `CREST_TUTORIAL_OUTPUT` before
starting Jupyter. Launch Jupyter from the repository root or from `tutorial/`.

## Follow the code

- [inputs.py](crest_spatial/inputs.py) verifies and loads the frozen files.
- [analysis.py](crest_spatial/analysis.py) aligns cell identifiers and checks
  the cluster and window counts.
- [plots.py](crest_spatial/plots.py) draws the full section and the window views.
- [results.py](crest_spatial/results.py) writes the count tables and the
  validation record.

Expect 468 C25 and 153 C27 cells in the full tissue section and 125 and 141
target cells in their respective windows. Check `tutorial_validation.json`
for the input checksums and verified counts. For the full eight-panel
manuscript redraw, see the [paper replay instructions](../paper/README.md).
Run this command from the repository root.

```bash
./crest --data-root /path/to/frozen-data --output-root /path/to/replay-output verify F7
```

To regenerate the executed notebook and standalone HTML, run
`CREST_DATA_ROOT=/path/to/restored/frozen-data python /path/to/CREST/tutorial/build_tutorial.py`
in an environment with Jupyter Client and IPython Kernel.
