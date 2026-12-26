"""Define input and output paths."""

import os
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("ISO_PHEWAS_WORK", REPOSITORY / "work")).expanduser().resolve()
INPUT = Path(os.environ.get("ISO_PHEWAS_INPUT", REPOSITORY / "inputs")).expanduser().resolve()

# Allow a custom clinical file
CLINICAL = Path(os.environ.get("ISO_PHEWAS_CLINICAL", INPUT / "clinical.parquet")).expanduser().resolve()

PREDICTION = WORK / "Multivariate_Six_Strata"
