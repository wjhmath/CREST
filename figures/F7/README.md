# Figure 7 — Xenium mouse brain spatial analysis

The frozen v17 renderer and its pinned v15/v13 readers reproduce panels a–h. The v17 source SHA-256 is `4f62296e082a33242c02c4b6e89d6192e9804aff249f0dd8efaa6133c8dffc50`. It reads saved coordinates, predictions from three seeds, the Allen computational reference, true cell and nuclear outlines, observed expression, and neighborhood rings. The two v15 heatmaps, the 29 × 29 correlation matrix, and neighborhood proportions are independently checked against saved tables before rendering.

| Panel | Replay and check |
|---|---|
| a | Full-section coordinates for 62,455 cells. C25 has 384 reference highlights, 468 predictions, and 379 overlapping cells. C27 has 134, 153, and 133, respectively. |
| b | Two 600 µm regions of interest with cell and nuclear outlines. White backgrounds for two 100 µm scale bars are reconstructed from final PDF coordinates. |
| c, d | Positive-value distributions and six local expression views from frozen counts and observed RNA. Target gene names use italics and RNA uses roman type, as in the manuscript. |
| e, f, g | Row-standardized C25/C27 heatmaps, three dendrogram leaf orders, and all 841 Pearson correlation values. |
| h | Chord diagram, composition bars, and near-versus-far paired differences from the saved category proportions and ring counts. The panel retains 468 and 153 centers and uses the heading “External neighbors.” |

The detailed `qa.json` reports matching pixel fingerprints for all 23 raster objects, text frequencies, page dimensions, and comparisons with two PDF engines. At 144 dpi, MuPDF reports channel differences in 48 of 1,274,208 pixels, with a maximum of 8/255. Poppler reports a maximum difference of 1/255. Differences lie within edited text and the edges of white backgrounds. The publisher and reproduction PDF hashes are recorded separately. The v17 source and reconstructed layout are archived. The exact historical post-processing script used for journal layout remains unidentified.

See the [spatial tutorial](../../tutorial/README.md) for a walk-through using the saved Figure 7 results.

## Verify this figure

Configure the data and runtime as described in the [main README](../../README.md),
then run `./crest verify F7` from the repository root. See the
[frozen input manifest](../../config/frozen_inputs.tsv) for the file fingerprints and
[the accepted PDF](../../publication/figures/F7.pdf) for the archived redraw.
The detailed figure evidence is included in the
[verified reproduction bundle](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08).
