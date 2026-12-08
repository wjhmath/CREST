"""Read-only checks and shared metadata rules for CREST method inputs."""

from pathlib import Path


def detect_cell_type_column(columns):
    """Return the observation column the method uses as reference cell types."""
    for name in ("cell_type", "level1class", "celltype"):
        if name in columns:
            return name
    return next((name for name in columns
                 if "type" in name.lower() or "class" in name.lower()), None)


def read_companion_cell_ids(data_path, n_cells):
    """Return positional IDs and the first readable companion CSV, if present."""
    import pandas as pd

    path = Path(data_path)
    for name in (f"{path.stem}_labels.csv", f"{path.stem}_labels_full.csv",
                 "labels.csv", "labels_full.csv"):
        candidate = path.with_name(name)
        if candidate.exists():
            try:
                frame = pd.read_csv(candidate)
                if "cell_id" in frame.columns and len(frame) == n_cells:
                    return frame["cell_id"].astype(str).tolist(), candidate
            except Exception:
                continue
            return None, candidate
    return None, None


def _expression_blocks(matrix):
    """Slice along the compressed axis for sparse inputs and by row otherwise."""
    by_column = getattr(matrix, "format", None) == "csc"
    axis = int(by_column)
    chunk = max(1, 1_000_000 // max(1, matrix.shape[1 - axis]))
    for offset in range(0, matrix.shape[axis], chunk):
        interval = slice(offset, offset + chunk)
        yield matrix[:, interval] if by_column else matrix[interval, :]


def check_input(data_path):
    """Inspect a readable H5AD without selecting genes, training or creating results."""
    import anndata as ad
    import numpy as np
    import scipy.sparse as sp

    path = Path(data_path)
    if not path.is_file():
        raise ValueError(f"Input file does not exist or is not a file: {path}")
    try:
        adata = ad.read_h5ad(path, backed="r")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"Could not read {path.name!r} as AnnData H5AD: {exc}") from exc

    try:
        try:
            matrix = adata.X
        except KeyError as exc:
            raise ValueError("AnnData .X must contain at least one cell and one gene.") from exc
        if matrix is None or min(adata.shape) == 0:
            raise ValueError("AnnData .X must contain at least one cell and one gene.")
        if matrix.shape != adata.shape:
            raise ValueError(f"AnnData .X shape {matrix.shape} does not match the cell and gene metadata shape {adata.shape}.")
        if np.dtype(matrix.dtype).kind not in "biuf":
            raise ValueError("AnnData .X must use a real numeric dtype for counts.")
        if not adata.var_names.is_unique:
            raise ValueError("AnnData gene identifiers in .var_names must be unique.")

        has_counts = False
        has_fractional_counts = False
        for block in _expression_blocks(matrix):
            values = block.data if sp.issparse(block) else np.asarray(block)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("AnnData .X must contain finite, nonnegative counts.")
            has_counts |= bool(values.any())
            if values.dtype.kind == "f":
                has_fractional_counts |= bool((values != np.trunc(values)).any())

        warnings = []
        if not has_counts:
            warnings.append("AnnData .X contains no nonzero counts.")
        if has_fractional_counts:
            warnings.append("AnnData .X contains non-integer values. CREST expects raw counts and normalizes .X during a method run.")
        if not adata.obs_names.is_unique:
            warnings.append("AnnData .obs_names are not unique. Use stable unique identifiers to match result rows.")

        label_column = detect_cell_type_column(adata.obs.columns)
        if label_column is not None and adata.obs[label_column].isna().any():
            warnings.append(f"Observation column {label_column!r} contains missing reference labels.")
        if "is_rare" in adata.obs.columns:
            rare_source = ".obs['is_rare']"
            try:
                rare_values = adata.obs["is_rare"].values
                if not np.isin(np.asarray(rare_values, dtype=float), [0, 1]).all():
                    raise ValueError
                rare_values.astype(int)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Optional .obs['is_rare'] labels must be binary values (0 or 1).") from exc
        elif label_column is not None:
            rare_source = "inferred for evaluation from reference groups below 5% of cells"
        else:
            rare_source = "no reference labels for rare-cell metrics"

        sidecar_ids, companion = read_companion_cell_ids(path, adata.n_obs)
        if companion is not None and sidecar_ids is None:
            warnings.append(f"{companion.name!r} is missing a cell_id column or does not have one row per cell. Results will use .obs_names instead.")
        if sidecar_ids is not None and len(set(sidecar_ids)) != len(sidecar_ids):
            warnings.append(f"{companion.name!r} contains duplicate cell_id values.")
        return {
            "cells": adata.n_obs,
            "genes": adata.n_vars,
            "dtype": str(matrix.dtype),
            "labels": f".obs[{label_column!r}]" if label_column is not None else "none",
            "rare_labels": rare_source,
            "cell_ids": companion.name if sidecar_ids is not None else ".obs_names",
            "warnings": warnings,
        }
    finally:
        adata.file.close()
