"""Download and clean the Pima Indians Diabetes dataset."""
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
CACHE = Path(__file__).resolve().parents[1] / "data" / "diabetes.csv"

FEATURES = [
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "pedigree", "age",
]
TARGET = "outcome"
# A zero in these columns is physically impossible: it means "not measured".
ZERO_IS_MISSING = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]


def load_raw() -> pd.DataFrame:
    """Return the dataset as published, downloading it on first use."""
    if not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True)
        pd.read_csv(URL, header=None, names=FEATURES + [TARGET]).to_csv(CACHE, index=False)
    return pd.read_csv(CACHE)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Mark impossible zeros as missing values."""
    out = df.copy()
    out[ZERO_IS_MISSING] = out[ZERO_IS_MISSING].replace(0, np.nan)
    return out
