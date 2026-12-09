# Manuscript source data and replay inputs

The November 28 manuscript version uses `CREST_Source_Data.xlsx` as its panel
data workbook. The frozen bundle includes this workbook and the saved inputs
used to redraw the figures. From the [unpacked bundle](README.md#restore-the-frozen-bundle-on-linux),
resolve each `path` in the [frozen input manifest](manifests/frozen_inputs.tsv)
relative to `payload/`. The workbook is under
`payload/CREST_repository_audit/final_trace_20261207/supplied_manuscript/data/`.
Its exact filename and SHA-256 are recorded in that manifest.

The workbook contains 61 worksheets. Start with `Source Data Legends` and
`Supplementary figure index`. Open the worksheets listed below for reported
panel values. Read the renderer sources and manifest to locate the files that
the replay actually opens. `./crest show FIGURE` lists all locked paths and
their individual hashes for that figure.

| Figure | Manuscript worksheets | Selected frozen inputs used by the replay |
|---|---|---|
| [F2](notes/figure_02_simulation.md) | `Fig. 2a`, `Fig. 2b`, `Fig. 2c`, `Fig. 2d` | The MAIN6 workbook supplies the detection records in 2a, per-type scores in 2b, and partitions in 2d. The renderer derives panel c metrics from the saved detection records in 2a. |
| [F3](notes/figure_03_real_benchmarks.md) | `Fig. 3a`, `Fig. 3b` | 3a uses workbook summaries and per-dataset metrics. 3b uses the saved retina layout for the accepted composite. The independent 3b redraw uses coordinates and calls from the workbook and `real_prediction_checks.tsv` for numerical cross-checks. |
| [F4](notes/figure_04_pancreas.md) | `Fig. 4a` through `Fig. 4h` | 4a–c use `cell_coordinates_and_labels.csv.gz`. 4d–e draw from `expression_for_figure.npz` and the saved gene selections, including `marker_blocks.csv`. 4f–h use saved beta-cell programs, pathway terms, and differential expression in `beta_program_scores.csv`, `ORA_displayed_terms.csv`, and `R12_vs_other_beta_DE.csv`. |
| [F5](notes/figure_05_kidney.md) | `Fig. 5a` through `Fig. 5g` | 5a uses the six `kidney_*_obs.csv` coordinate tables, which correspond to the six adjacent tables within `Fig. 5a`. 5b uses `panel_b_display_coordinates.csv.gz`; 5c uses the `B_mean_expression*` and `B_detection_percent.csv` tables. 5d–e use `C_RNA_library_prevalence.csv` and `GSE207020_library_abundance.csv`. 5f–g use `calibration_rule.json`, the Day14R/Day14L saved calls and coordinates, and `F_annular_neighbourhood.csv` / `F_neighbourhood_composition_enrichment.csv`. |
| [F6](notes/figure_06_proteomics.md) | `Fig. 6a` through `Fig. 6f` | 6a–c use `ALL_CELL_DISPLAY.csv`, `B_ALL_CLUSTER_DOTS.csv`, `C_FEATURE_SCALES.csv` and the observed cell-MAD values. 6d uses `D_OBSERVED_HEATMAP.npy` and `D_COLUMN_ORDER.csv`. 6e–f use `E_DISTRIBUTION_INFO.csv`, `F_ALL_MATCHED_EFFECTS.csv` and the matching table `F_FROZEN_MATCHED_PAIRS.csv`. |
| [F7](notes/figure_07_spatial.md) | `Fig. 7a` through `Fig. 7h` | 7a–b use `ALL_CELL_DISPLAY.csv.gz`, the Allen computational reference, `ROI_GEOMETRY.json`, and frozen cell/nuclear boundaries. 7c–d use `POSITIVE_RNA_HISTOGRAMS.csv.gz`, `RNA_VALUES.csv.gz`, and `RNA_MAP_SCALES.csv`. 7e–g use `C25_RNA_ROW_Z.csv`, `C27_RNA_ROW_Z.csv`, `CLUSTER_COLUMN_ORDER.csv`, and `ALL5006_CLUSTER_CORRELATION.csv`. 7h uses `EXTERNAL_50UM_FRACTIONS.csv` and `ALL_CENTRE_ANNULUS_COUNTS.csv.gz`. |
| [F8](notes/figure_08_clonal_fate.md) | `Fig. 8a` through `Fig. 8f` | 8a–c use `VIS_COORDINATES.csv`, `ALL16_STATE_PROGRAMMES.csv`, and saved marker expression. 8d–e use frozen clone profiles and recovery contrasts in `ALL_816_CLONES.csv.gz` and `ALL_SIX_TREATMENT_EFFECTS.csv`, with program scores from the v21 tables. 8f uses `ENDPOINT_GROUP_PROGRAMMES.csv` and `ENDPOINT_GROUP_SUPPORT.csv`. The v22 `INPUT_SHA256.json` identifies the exact accepted input set. |
| [S1](notes/supplementary_01_real_benchmarks.md) | `Supp. Fig. 1a` through `Supp. Fig. 1g` | The renderer reads all seven worksheets for detection, paired false positives, and partitions. It recomputes the summary means and quartiles from those saved per-run values. |
| [S2](notes/supplementary_02_rare_cell_atlas.md) | `Supp. Fig. 2` | The worksheet is aligned by type ID to `atlas_recall_matrix.csv` and `atlas_page_index.csv`. Those saved tables determine the recall values and seven-page order. |
| [S3](notes/supplementary_03_ablation.md) | `Supp. Fig. 3` | The renderer aggregates the archived `ALL_METRICS.csv` evaluation table and checks against the accepted terminal figure. |
| [S4](notes/supplementary_04_leiden_resolution.md) | `Supp. Fig. 4a` through `Supp. Fig. 4h`, plus `S4 matched runs` | The renderer reads `scores_by_seed.csv` and compares with the manuscript panel worksheets. The `S4 matched runs` sheet gives the corresponding 270 matched method/run records for inspection. |

The manuscript-side files `ROI_vertices/Figure7b_cell_boundaries.csv.gz` and
`ROI_vertices/Figure7b_nucleus_boundaries.csv.gz` accompany the Figure 7b
source-data material. The replay bundle provides the separately named locked
`cell_boundaries.csv.gz` and `nucleus_boundaries.csv.gz` inputs.

The [upstream result index](manifests/upstream_results.tsv) records historical
predictions, coordinates, and statistics. See the [availability drafts](availability.md)
for upstream dataset identifiers and the existing frozen archive.
