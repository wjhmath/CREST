# Inspect saved CREST calls in human pancreas scRNA-seq

This example uses the saved cell assignments from [GSE84133](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133) in Figure 4. It runs on CPU with Python 3 and uses one 122,142-byte table from the [frozen release bundle](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08).

## Extract and check the example table

Set `archive` to the downloaded archive on your compute host.

```bash
archive="/path/to/CREST_experimental_reproduction_20261208.tar.gz"
member="CREST_experimental_reproduction_20261208/payload/RARECELL/scRareCell/paper_figures/Figure4_pancreas/runs/reference_style_v3/20261005_212641_76459/source_data/cell_coordinates_and_labels.csv.gz"
table="pancreas-example/cell_coordinates_and_labels.csv.gz"
mkdir -p pancreas-example
tar -xOzf "$archive" "$member" > "$table"
printf '%s  %s\n' '8be371bbcbd15494089fcc17a7adde88eebc5adf661f60caee65a991a5deb8a9' "$table" | sha256sum -c -
```

## Read the cell-level results

```bash
python - "$table" <<'PY'
import csv
import gzip
import sys
from collections import Counter

with gzip.open(sys.argv[1], "rt", newline="") as table:
    calls = Counter(row["is_rare_pred"] for row in csv.DictReader(table))

print(f"Cells: {sum(calls.values()):,}")
print(f"Rare calls: {calls['1']:,}")
print(f"Other cells: {calls['0']:,}")
PY
```

The saved table yields these counts.

```text
Cells: 8,569
Rare calls: 3,017
Other cells: 5,552
```

The archived table pairs each `cell_id` with a `predicted_label`, an `is_rare_pred` flag and the two saved t-SNE coordinates. The counts above cover all saved calls in this dataset. The [accepted PDF](../paper/reference/F4.pdf) shows the human-pancreas case, and the [Figure 4 instructions](../paper/README.md#reproduce-one-figure) reproduce it using the complete frozen inputs. To fit CREST to your own H5AD file, follow the [method quickstart](../README.md#run-crest-on-scrna-seq-counts).
