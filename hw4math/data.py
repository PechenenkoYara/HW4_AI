"""Data loading and the fixed validation split."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

KAGGLE_DIR = "/kaggle/input/ukrainian-school-math-slm-hw4-ucu-ai-2026"
SPLIT_FILE = Path(__file__).resolve().parent.parent / "splits" / "val_ids.csv"


def find_data_dir(data_dir: str | None = None) -> Path:
    candidates = [data_dir, os.environ.get("HW4_DATA"), KAGGLE_DIR, "data", "../data"]
    for c in candidates:
        if c and (Path(c) / "train.csv").exists():
            return Path(c)
    # any Kaggle input folder (at any depth, e.g. /kaggle/input/competitions/<slug>/) with train+test
    if Path("/kaggle/input").exists():
        for p in sorted(Path("/kaggle/input").rglob("train.csv")):
            if (p.parent / "test.csv").exists():
                return p.parent
    raise FileNotFoundError(
        "train.csv not found. Attach the competition data (right panel -> Add Input -> the competition), "
        "or set os.environ['HW4_DATA'] to the folder with train.csv")


def load_all(data_dir: str | None = None):
    d = find_data_dir(data_dir)
    train = pd.read_csv(d / "train.csv", dtype=str, keep_default_na=False)
    test = pd.read_csv(d / "test.csv", dtype=str, keep_default_na=False)
    sample = pd.read_csv(d / "sample_submission.csv", dtype=str)
    return train, test, sample


def make_split(train: pd.DataFrame, frac: float = 0.2, seed: int = 42) -> pd.Series:
    """Stratified by skill. Returns the validation ids."""
    val = train.groupby("skill", group_keys=False).sample(frac=frac, random_state=seed)
    return val["id"].sort_values().reset_index(drop=True)


def get_split(train: pd.DataFrame):
    """(train_part, val_part). The split is stored in splits/val_ids.csv so it never changes."""
    if SPLIT_FILE.exists():
        val_ids = set(pd.read_csv(SPLIT_FILE, dtype=str)["id"])
    else:
        ids = make_split(train)
        SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        ids.to_frame("id").to_csv(SPLIT_FILE, index=False)
        val_ids = set(ids)
    is_val = train["id"].isin(val_ids)
    return train[~is_val].reset_index(drop=True), train[is_val].reset_index(drop=True)
