from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data")


def read(suffix):
    return pd.concat([pd.read_csv(DATA / f"{prefix}{suffix}.csv").assign(league=prefix)
                      for prefix in ("M", "W")], ignore_index=True)


def seed_number(seeds):
    return seeds.str.extract(r"(\d+)", expand=False).astype(int)
