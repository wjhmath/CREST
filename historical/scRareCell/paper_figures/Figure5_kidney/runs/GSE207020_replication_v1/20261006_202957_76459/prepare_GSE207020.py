#!/usr/bin/env python3

from pathlib import Path
import argparse
import gzip
import hashlib
import json
import re

import numpy as np
import pandas as pd

from scipy import sparse
from scipy.io import mmread

import anndata as ad


MARKERS = {
    "PT": [
        "Lrp2",
        "Slc34a1",
        "Slc5a2",
        "Slc22a6",
    ],

    "Injury": [
        "Havcr1",
        "Krt8",
        "Krt18",
        "Lcn2",
    ],

    "Cycle": [
        "Mki67",
        "Top2a",
        "Ube2c",
        "Ccnb1",
    ],

    "Inflam": [
        "Vcam1",
        "Ccl2",
        "Cd44",
        "Spp1",
    ],
}


def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as handle:

        for block in iter(
            lambda: handle.read(4 * 1024**2),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def sample_group(name):

    # The order is deliberate.

    if "Ctrl_x_dox" in name:
        return "Ctrl+dox"

    if "Control" in name:
        return "Ctrl"

    if "Hour8" in name:
        return "8 h"

    if "Hour24" in name:
        return "24 h"

    if "Hour48_L" in name:
        return "48 h IRI"

    if "Hour48_R" in name:
        return "48 h contra"

    if "Day6" in name:
        return "6 d"

    if "Day12" in name:
        return "12 d"

    if "week4" in name:
        return "28 d"

    raise ValueError(
        "Unrecognized sample name: "
        + name
    )


def side(name):

    if "Hour48_L" in name:
        return "IRI"

    if "Hour48_R" in name:
        return "contralateral"

    return "NA"


def replicate(name):

    hit = re.search(
        r"_([abc])$",
        name,
    )

    return (
        hit.group(1)
        if hit
        else "NA"
    )


def paths_for_matrix(matrix_path):

    sample = matrix_path.name[
        :-len("_matrix.mtx.gz")
    ]

    feature = (
        matrix_path.parent
        /
        (
            sample
            + "_features.tsv.gz"
        )
    )

    barcode = (
        matrix_path.parent
        /
        (
            sample
            + "_barcodes.tsv.gz"
        )
    )

    return (
        sample,
        feature,
        barcode,
    )


def read_features(path):

    frame = pd.read_csv(
        path,
        sep="\t",
        header=None,
        dtype=str,
        keep_default_na=False,
    )

    if frame.shape[1] < 2:

        raise RuntimeError(
            "features.tsv has fewer than two columns: "
            + str(path)
        )


    gene_id = (
        frame.iloc[:, 0]
        .astype(str)
        .to_numpy()
    )

    symbol = (
        frame.iloc[:, 1]
        .astype(str)
        .str.strip()
        .to_numpy()
    )


    # Avoid blank gene symbols by using the stable feature ID.
    empty = np.array([
        (
            x == ""
            or x.lower() in {
                "nan",
                "none",
                "na",
            }
        )
        for x in symbol
    ])


    symbol[
        empty
    ] = gene_id[
        empty
    ]


    if frame.shape[1] >= 3:

        feature_type = (
            frame.iloc[:, 2]
            .astype(str)
            .to_numpy()
        )

        if np.any(
            feature_type
            ==
            "Gene Expression"
        ):

            keep = (
                feature_type
                ==
                "Gene Expression"
            )

        else:

            keep = np.ones(
                len(frame),
                dtype=bool,
            )

    else:

        keep = np.ones(
            len(frame),
            dtype=bool,
        )


    return (
        gene_id,
        symbol,
        keep,
    )


def unique_symbols(symbols):

    # Preserve first occurrence.
    return (
        pd.Index(
            symbols
        )
        .drop_duplicates()
        .to_numpy(
            dtype=str
        )
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mexdir",
        required=True,
    )

    parser.add_argument(
        "--out",
        required=True,
    )

    args = parser.parse_args()

    mexdir = Path(
        args.mexdir
    )

    out = Path(
        args.out
    )

    prepared = (
        out
        / "prepared"
    )

    audit = (
        out
        / "audit"
    )

    prepared.mkdir(
        parents=True,
        exist_ok=True,
    )

    audit.mkdir(
        parents=True,
        exist_ok=True,
    )


    matrices = sorted(
        mexdir.rglob(
            "*_matrix.mtx.gz"
        )
    )


    if len(matrices) != 25:

        raise RuntimeError(
            "Expected 25 matrices, found "
            + str(
                len(matrices)
            )
        )


    # ========================================================
    # PASS 1
    #
    # Read FEATURES ONLY.
    # Determine the gene-symbol intersection across all
    # 25 libraries before loading any count matrix.
    # ========================================================

    print("")
    print("=" * 72)
    print("PASS 1 — FEATURE HARMONIZATION")
    print("=" * 72)


    feature_info = {}

    common = None

    first_unique_order = None

    feature_audit = []


    for i, matrix_path in enumerate(
        matrices
    ):

        (
            sample,
            feature_path,
            barcode_path,
        ) = paths_for_matrix(
            matrix_path
        )


        if not feature_path.exists():
            raise FileNotFoundError(
                feature_path
            )

        if not barcode_path.exists():
            raise FileNotFoundError(
                barcode_path
            )


        (
            gene_id,
            symbol,
            keep,
        ) = read_features(
            feature_path
        )


        ge_symbol = symbol[
            keep
        ]


        unique = unique_symbols(
            ge_symbol
        )


        current_set = set(
            unique
        )


        if common is None:

            common = current_set

            first_unique_order = (
                unique.copy()
            )

        else:

            common &= (
                current_set
            )


        feature_info[
            sample
        ] = {
            "gene_id":
                gene_id,

            "symbol":
                symbol,

            "keep":
                keep,

            "unique":
                unique,

            "matrix":
                matrix_path,

            "features":
                feature_path,

            "barcodes":
                barcode_path,
        }


        feature_audit.append({
            "sample":
                sample,

            "n_features_total":
                int(
                    len(
                        gene_id
                    )
                ),

            "n_gene_expression_rows":
                int(
                    keep.sum()
                ),

            "n_unique_gene_symbols":
                int(
                    len(
                        unique
                    )
                ),

            "n_duplicate_symbol_rows":
                int(
                    keep.sum()
                    -
                    len(
                        unique
                    )
                ),
        })


        print(
            f"[FEATURE {i+1:02d}/25]",
            sample,
            "rows=",
            len(
                gene_id
            ),
            "GE=",
            int(
                keep.sum()
            ),
            "unique_symbols=",
            len(
                unique
            ),
        )


    # Preserve first-library ordering,
    # but only genes shared by ALL samples.
    shared_genes = np.array([
        gene
        for gene in first_unique_order
        if gene in common
    ])


    print("")
    print(
        "[SHARED GENES]",
        len(
            shared_genes
        ),
    )


    if len(
        shared_genes
    ) < 15000:

        raise RuntimeError(
            "Fewer than 15,000 gene symbols are shared "
            "across all 25 libraries. Stop and inspect."
        )


    # No case-insensitive duplicates.
    shared_upper = np.char.upper(
        shared_genes.astype(str)
    )


    if len(
        set(
            shared_upper
        )
    ) != len(
        shared_upper
    ):

        duplicated = (
            pd.Series(
                shared_upper
            )
            .value_counts()
        )

        duplicated = (
            duplicated[
                duplicated > 1
            ]
        )

        raise RuntimeError(
            "Case-insensitive duplicate shared symbols:\n"
            + duplicated.head(
                30
            ).to_string()
        )


    pd.DataFrame(
        feature_audit
    ).to_csv(
        audit
        / "sample_feature_audit.csv",
        index=False,
    )


    pd.DataFrame({
        "gene":
            shared_genes
    }).to_csv(
        prepared
        / "genes.csv",
        index=False,
    )


    # ========================================================
    # Marker availability on the harmonized feature set
    # ========================================================

    gene_lookup = {
        gene: index
        for index, gene in enumerate(
            shared_upper
        )
    }


    marker_indices = {}


    for block, candidates in (
        MARKERS.items()
    ):

        present = [
            gene
            for gene in candidates
            if gene.upper()
            in gene_lookup
        ]


        if len(
            present
        ) < 2:

            raise RuntimeError(
                f"{block}: fewer than two markers "
                f"remain after gene harmonization: {present}"
            )


        marker_indices[
            block
        ] = [
            gene_lookup[
                gene.upper()
            ]
            for gene in present
        ]


        print(
            "[MARKERS]",
            block,
            "=>",
            ", ".join(
                present
            ),
        )


    # ========================================================
    # PASS 2
    #
    # Load each raw matrix.
    # Aggregate duplicated symbols within that sample.
    # Reorder to the 25-sample gene intersection.
    # ========================================================

    print("")
    print("=" * 72)
    print("PASS 2 — RAW COUNT ALIGNMENT")
    print("=" * 72)


    matrix_blocks = []

    metadata_blocks = []

    sample_summary = []

    total_offset = 0


    for i, matrix_path in enumerate(
        matrices
    ):

        (
            sample,
            feature_path,
            barcode_path,
        ) = paths_for_matrix(
            matrix_path
        )


        info = (
            feature_info[
                sample
            ]
        )


        keep = (
            info[
                "keep"
            ]
        )

        symbols = (
            info[
                "symbol"
            ][
                keep
            ]
        )


        unique = (
            info[
                "unique"
            ]
        )


        print(
            f"[MATRIX {i+1:02d}/25]",
            sample,
            flush=True,
        )


        with gzip.open(
            matrix_path,
            "rb",
        ) as handle:

            matrix = mmread(
                handle
            ).tocsr()


        if matrix.shape[0] != len(
            info[
                "gene_id"
            ]
        ):

            raise RuntimeError(
                f"{sample}: matrix rows "
                f"{matrix.shape[0]} != feature rows "
                f"{len(info['gene_id'])}"
            )


        # Keep Gene Expression rows only.
        matrix = matrix[
            keep,
            :
        ]


        # ----------------------------------------------------
        # Aggregate duplicate gene symbols in this sample.
        # ----------------------------------------------------

        inverse = (
            pd.Index(
                unique
            )
            .get_indexer(
                symbols
            )
        )


        if np.any(
            inverse < 0
        ):

            raise RuntimeError(
                sample
                +
                ": internal duplicate-symbol mapping failed"
            )


        aggregator = sparse.csr_matrix(
            (
                np.ones(
                    len(
                        inverse
                    ),
                    dtype=np.int32,
                ),
                (
                    inverse,
                    np.arange(
                        len(
                            inverse
                        )
                    ),
                ),
            ),
            shape=(
                len(
                    unique
                ),
                len(
                    symbols
                ),
            ),
        )


        # unique_gene x cell
        matrix = (
            aggregator
            @
            matrix
        ).tocsr()


        # ----------------------------------------------------
        # Reorder/subset to shared gene symbols.
        # ----------------------------------------------------

        sample_gene_lookup = {
            gene: j
            for j, gene in enumerate(
                unique
            )
        }


        shared_rows = np.array([
            sample_gene_lookup[
                gene
            ]
            for gene in shared_genes
        ])


        matrix = (
            matrix[
                shared_rows,
                :
            ]
            .T
            .tocsr()
        )


        # ----------------------------------------------------
        # Barcodes
        # ----------------------------------------------------

        barcodes = (
            pd.read_csv(
                barcode_path,
                sep="\t",
                header=None,
                dtype=str,
            )
            .iloc[
                :,
                0
            ]
            .astype(str)
            .to_numpy()
        )


        if matrix.shape[0] != len(
            barcodes
        ):

            raise RuntimeError(
                sample
                +
                ": barcode/matrix cell mismatch"
            )


        n_cells = (
            matrix.shape[0]
        )


        model_ids = np.array([
            "cell_"
            +
            str(
                total_offset
                +
                j
            )
            for j in range(
                n_cells
            )
        ])


        metadata = pd.DataFrame({
            "model_id":
                model_ids,

            "sample_cell_id":
                [
                    sample
                    + "::"
                    + barcode
                    for barcode in barcodes
                ],

            "sample":
                sample,

            "group":
                sample_group(
                    sample
                ),

            "side":
                side(
                    sample
                ),

            "replicate":
                replicate(
                    sample
                ),

            "barcode":
                barcodes,
        })


        if metadata[
            "sample_cell_id"
        ].duplicated().any():

            raise RuntimeError(
                sample
                +
                ": duplicated cell IDs"
            )


        matrix_blocks.append(
            matrix
        )

        metadata_blocks.append(
            metadata
        )


        sample_summary.append({
            "sample":
                sample,

            "group":
                sample_group(
                    sample
                ),

            "side":
                side(
                    sample
                ),

            "replicate":
                replicate(
                    sample
                ),

            "n_cells":
                n_cells,

            "n_nonzero_counts":
                int(
                    matrix.nnz
                ),
        })


        total_offset += (
            n_cells
        )


    # ========================================================
    # Combined raw-count matrix
    # ========================================================

    X = sparse.vstack(
        matrix_blocks,
        format="csr",
    )


    metadata = pd.concat(
        metadata_blocks,
        ignore_index=True,
    )


    if X.shape != (
        len(
            metadata
        ),
        len(
            shared_genes
        ),
    ):

        raise RuntimeError(
            "Combined matrix dimension mismatch"
        )


    if metadata[
        "model_id"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicated anonymous model IDs"
        )


    if metadata[
        "sample_cell_id"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicated biological cell IDs"
        )


    if np.any(
        X.data < 0
    ):

        raise RuntimeError(
            "Negative raw counts"
        )


    print("")
    print(
        "[COMBINED SHAPE]",
        X.shape,
    )

    print(
        "[COMBINED NNZ]",
        X.nnz,
    )

    print("")
    print(
        pd.DataFrame(
            sample_summary
        ).to_string(
            index=False
        )
    )


    # ========================================================
    # Save post-hoc-only metadata
    # ========================================================

    metadata.to_csv(
        prepared
        / "metadata_POSTHOC_ONLY.csv.gz",
        index=False,
    )


    pd.DataFrame(
        sample_summary
    ).to_csv(
        prepared
        / "sample_manifest.csv",
        index=False,
    )


    # ========================================================
    # MODEL INPUT
    #
    # Deliberately contains NO sample/time/side/replicate.
    # ========================================================

    model_obs = pd.DataFrame(
        index=pd.Index(
            metadata[
                "model_id"
            ].astype(str),
            name=None,
        )
    )


    model_var = pd.DataFrame(
        index=pd.Index(
            shared_genes,
            name=None,
        )
    )


    adata = ad.AnnData(
        X=X,
        obs=model_obs,
        var=model_var,
    )


    model_input = (
        prepared
        / "GSE207020_labelblind_raw.h5ad"
    )


    print("")
    print(
        "[WRITE MODEL INPUT]",
        model_input,
        flush=True,
    )


    adata.write_h5ad(
        model_input,
        compression="gzip",
    )


    del adata


    # ========================================================
    # Save only small post-hoc marker matrices
    # ========================================================

    marker_union = sorted(
        set(
            index
            for indices in marker_indices.values()
            for index in indices
        )
    )


    sparse.save_npz(
        prepared
        / "marker_counts.npz",
        X[
            :,
            marker_union
        ].tocsr(),
    )


    pd.DataFrame({
        "matrix_column":
            np.arange(
                len(
                    marker_union
                )
            ),

        "gene":
            shared_genes[
                marker_union
            ],
    }).to_csv(
        prepared
        / "marker_genes.csv",
        index=False,
    )


    library_size = np.asarray(
        X.sum(
            axis=1
        )
    ).ravel().astype(
        np.float32
    )


    if np.any(
        library_size <= 0
    ):

        zero = int(
            np.sum(
                library_size
                <= 0
            )
        )

        raise RuntimeError(
            f"{zero} zero-count cells after shared-gene harmonization"
        )


    np.save(
        prepared
        / "library_size.npy",
        library_size,
    )


    # ========================================================
    # Read-back leakage audit
    # ========================================================

    check = ad.read_h5ad(
        model_input,
        backed="r",
    )


    model_obs_columns = list(
        check.obs.columns
    )


    if model_obs_columns:

        raise RuntimeError(
            "Metadata leaked into model input: "
            + str(
                model_obs_columns
            )
        )


    if check.shape != X.shape:

        raise RuntimeError(
            "Written h5ad shape mismatch"
        )


    check.file.close()


    # ========================================================
    # Audit manifest
    # ========================================================

    feature_frame = pd.DataFrame(
        feature_audit
    )


    manifest = {
        "dataset":
            "GSE207020",

        "n_samples":
            25,

        "n_cells":
            int(
                X.shape[0]
            ),

        "n_shared_gene_symbols":
            int(
                X.shape[1]
            ),

        "minimum_sample_unique_genes":
            int(
                feature_frame[
                    "n_unique_gene_symbols"
                ].min()
            ),

        "maximum_sample_unique_genes":
            int(
                feature_frame[
                    "n_unique_gene_symbols"
                ].max()
            ),

        "feature_harmonization":
            (
                "Gene Expression features -> "
                "aggregate duplicated gene symbols within sample -> "
                "intersection of gene symbols across all 25 samples"
            ),

        "counts":
            "raw counts; no normalization before scRareCell",

        "model_obs_columns":
            model_obs_columns,

        "model_input":
            str(
                model_input
            ),

        "model_input_sha256":
            sha(
                model_input
            ),

        "posthoc_metadata":
            str(
                prepared
                / "metadata_POSTHOC_ONLY.csv.gz"
            ),

        "posthoc_metadata_sha256":
            sha(
                prepared
                / "metadata_POSTHOC_ONLY.csv.gz"
            ),

        "important":
            (
                "sample/group/side/replicate are excluded "
                "from model_input.h5ad and are unlocked only "
                "after scRareCell inference"
            ),
    }


    (
        audit
        / "PREPARE_MANIFEST.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf8",
    )


    print("")
    print("=" * 72)
    print("PREPARATION COMPLETE")
    print("=" * 72)

    print(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
