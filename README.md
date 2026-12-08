# CREST

CREST identifies rare cell populations in single-cell data. This repository provides the method source, a spatial tutorial, and the workflow for reproducing 11 experimental figures from the November 28, 2026 manuscript.

| Start here | Where to go |
| --- | --- |
| Explore the method | [Python package](src/crest/) |
| Follow a spatial example | [Figure 7 Xenium tutorial](tutorial/README.md) |
| Verify a paper figure | [Paper replay guide](paper/README.md) |
| Browse the figure outputs | [Accepted PDFs](paper/reference/) |

![Figure 7 spatial tutorial preview](tutorial/example_output/f7_whole_section.png)

## Method code

`src/crest/` contains the dataset loader and feature selection, the encoder, SDCLR, ConMix, and the training pipeline. From the checkout root, use a compatible Python environment to inspect the method's command-line interface.

```bash
PYTHONPATH="$PWD/src" python -m crest --help
```

The worked example uses saved cluster assignments and spatial coordinates. The [tutorial](tutorial/README.md) shows the input checks, cell alignment, and plotting in order.

## Paper figures

The paper workflow uses saved predictions, partitions, coordinates, statistics, and source tables. Its [figure catalog](paper/manifests/figures.tsv) maps each figure to its renderer and accepted output. Set the data, environment, and output locations for your server using the [replay guide](paper/README.md).

Original dataset conversion scripts are recorded in the research archive. The [upstream index](paper/manifests/upstream_results.tsv) traces the prepared inputs and results used by this checkout.
