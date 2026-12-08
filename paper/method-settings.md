# Recorded method settings and data roles

These settings describe the original analyses that produced the frozen results.
The [paper workflow](README.md) reads those results, and the
[public CLI](../src/crest/cli.py) documents the parameters for a new fit.
The table below distinguishes historical run arguments, manuscript settings,
and values supplied as CLI or implementation defaults.

## Original benchmark fits

The original audit table `final_trace_20261207/method_run_parameters.tsv`
indexes 164 preserved log records and their SHA-256 hashes. The table records
completion for both training stages and result generation. Some analyses reuse
the same underlying runs. The training rows comprise 60 MAIN6 simulated fits,
20 FINAL20 real-data fits, two kidney fits, three protein fits, three spatial
brain fits, one melanoma fit, 45 ablation runs, and 30 encoders indexed for the
matched Leiden analysis.

| Setting | Recorded value or source |
|---|---|
| Training stages | 30 pruning-guided contrastive epochs and 30 representation-mixing epochs in all 164 indexed logs. The five-dataset ablation keeps both 30-epoch stages for all three arms. |
| MAIN6 and FINAL20 seeds | The fit seed is 42 in each of the 60 simulated and 20 real benchmark records. |
| Shared logged model and batching arguments | Initial learning rate 0.2, mini-batch size 256, embedding width 128, masking probability 0.30, contrastive temperature 0.5, and 50 candidate random groups. The ordinary full-model magnitude pruning fraction is 0.75. The population-size cutoff for candidate rare clusters is less than 5% of dataset cells (`rare_threshold=0.05`). |
| Documented optimizer and schedule | Manuscript Methods and Supplementary Table S1 specify SGD, momentum 0.9, weight decay 0.0001, and cosine annealing within each stage. The corresponding implementation is in [SDCLR](../src/crest/sdclr.py), [ConMix](../src/crest/conmix.py), and [training orchestration](../src/crest/train.py). |
| Documented embedding and partitioning | The manuscript specifies encoder widths `G → 256 → 64 → 128`, contrastive and expression-PCA dimension candidates `{30, 50, 80}` and `{20, 30, 50}`, and dimension caps. The probe uses Leiden with `k=10` and resolution `0.5`. The consensus grid uses `k ∈ {5, 10, 15}` and resolutions `{0.1, 0.2, 0.3, 0.5, 0.8}`. Otsu candidate thresholds are `0.05, 0.10, …, 0.90`, with invalid splits excluded. The original audit table records selected fusion dimensions, valid ensemble calls, and the final threshold where present. |

The RNA preprocessing documented in Methods and Supplementary Table S1
requests up to 2,000 Seurat-v3 highly variable genes, normalizes each cell to
10,000 counts, applies `log1p`, and standardizes each retained feature.
The loader has a variance-selection fallback, and the general benchmark logs
show the requested count and selected dimension. The historical per-run
algorithm branch is documented where a guard recorded it. The Methods
identify the study-provided processed expression inputs for GSE115469 and
GSE45719. The implementation that handles these choices is documented in
[the dataset module](../src/crest/dataset.py).

## Data roles and evaluation units

| Figures | Recorded data roles and analysis settings |
|---|---|
| F2 | Six simulated scenarios each contribute ten inputs of 5,000 cells and 3,000 genes sampled from the 10x PBMC parent matrix. Creation seeds 42–51 identify the simulated inputs, and the subsequent CREST fit for each input uses seed 42 with 2,000 selected features. The frozen detection and partition scores compare dataset-specific calls with the matching saved labels. The earlier audit checks each simulated input and its labels against the parent matrix. |
| F3, S1 and S2 | Twenty named real datasets contribute the FINAL20 input matrices and saved predictions. The F3a and S1 detection metrics are evaluated on cells with reference annotations. Panel 3a's BPMS summary uses the ten shared datasets. The atlas uses rare reference populations matched by type ID. The mouse retina calls and shared UMAP in F3b come from the frozen evaluation materials. |
| F4 | The pancreas figure uses the archived GSE84133 FINAL20 fit. The original run log records 8,569 cells and 2,000 selected features. The frozen beta-cell program analyses operate on the annotated beta-cell subset used by the paper. |
| F5 | The original audit identifies two separate seed-42 RNA fits with 30+30 epochs. GSE139107 is the discovery cohort (24 libraries, six stages, 126,578 cells and 50,175 proximal tubule cells). GSE207020 is the external RNA cohort (25 libraries). The spatial `calibration_rule.json` records Jaccard optimization against the Day14R failed-repair proximal tubule reference within the mapped proximal tubule gate. Day14L uses the same absolute C8-like threshold, 0.2977436. |
| F6 | The aortic protein adapter uses a 3,475 × 1,990 protein input with seeds 42, 43, and 44, with seed 42 used for the main display. The adapter audit records the protein observation and cell-MAD preprocessing and its dedicated path through the model, using 30+30 epochs. |
| F7 | The raw Xenium matrix has 63,173 cells and 5,006 expression features. The saved filters require at least 100 RNA counts, at least 50 detected genes, and positive cell area; 62,455 cells enter the RNA runs. The logs and guards for seeds 42, 43, and 44 record Seurat-v3 selection of 2,000 features followed by core normalization, `log1p`, and standardization, with fallback disabled. The main display uses the frozen seed-42 results. The Allen computational reference and ROI boundaries support retrospective annotation and spatial checks. |
| F8 | The GSE279162 fit uses pretreatment melanoma cells, with seed 42 and 2,000 selected features. The six treatment endpoint groups provide downstream measurements for the frozen clone recovery comparisons. |
| S3 | Five datasets contribute three seed-matched replicates and three arms per replicate. The arms are the full method, removal of pruning (pruning fraction 0), and replacement of random mixing with cell-wise contrastive loss. Both stages retain 30 epochs in each arm. Statistics first combine repeats within datasets and then weight the five datasets equally. |
| S4 | Ten datasets with seeds 42–44 contribute 30 matched frozen embeddings. Each embedding is scored for the consensus method and for eight Leiden resolutions at fixed `k=10`: 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, and 2.0. The existing encoder reports 30+30 epochs. The [source-data index](source-data.md) links the 270 recorded score rows to the manuscript. |

## Evidence locations

- In the author-side audit, `final_trace_20261207/method_parameters.tsv`
  aligns Methods and Table S1 to the implementation, and
  `method_run_parameters.tsv` holds each log reference, SHA-256, and recorded
  setting. `sim_60_inputs.tsv` and `sim_60_core_log_parameters.tsv`
  record the simulated input metadata and fit arguments separately.
- On an extracted bundle, `./crest show F7` locates the three locked
  `COMPLETED_MANIFEST.json` files and aligned prediction files relative to
  `payload/`. `./crest show F5` locates `calibration_rule.json`, the fixed
  projection calls, and the case source manifest. `./crest show S4` locates
  the locked `scores_by_seed.csv` matched-input table.
- The [frozen input manifest](manifests/frozen_inputs.tsv) gives exact
  relative paths and hashes for these replay inputs, and the
  [upstream result index](manifests/upstream_results.tsv) identifies the
  corresponding historical intermediate results.
