"""CREST: Complementary representation fusion and ensemble consensus for rare cell identification."""

from .metrics import (
    bpms_score,
    evaluate_clustering,
    evaluate_detection,
    gmean_score,
    purity_score,
)
from .model import CREST, run_crest
from .preprocess import (
    preprocess_proteomics,
    preprocess_rna,
    preprocess_spatial,
)

__version__ = "1.0.0"

__all__ = [
    "CREST",
    "run_crest",
    "preprocess_rna",
    "preprocess_spatial",
    "preprocess_proteomics",
    "bpms_score",
    "evaluate_clustering",
    "evaluate_detection",
    "gmean_score",
    "purity_score",
    "__version__",
]
