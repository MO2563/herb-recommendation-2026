"""Official data loading helpers for the herb recommendation experiments.

The functions in this module only read the supplied CSV/NPZ files. Derived
predictions are always written by model code; no prediction file is edited by
hand.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def read_vocab(path: Path, id_col: str, name_col: str) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = [""] * len(rows)
    for row in rows:
        out[int(row[id_col])] = row[name_col]
    return out


def load_official(data_dir: str | Path):
    """Return feature matrix, binary label matrix and the two vocabularies.

    Rows/columns are indexed by the official integer IDs. Training records
    are user_id 0..27011 in the supplied release; test records are 27012..33764.
    """
    data_dir = Path(data_dir)
    herbs = read_vocab(data_dir / "items.csv", "item_id", "herb_name")
    symptoms = read_vocab(data_dir / "symptoms.csv", "symptom_id", "symptom_name")
    users = {}
    with (data_dir / "user_features.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            users[int(row["user_id"])] = json.loads(row["symptom_ids"])
    test_users = {}
    with (data_dir / "test.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            test_users[int(row["user_id"])] = json.loads(row["symptom_ids"])
    n_train = 27012
    assert sorted(users) == list(range(n_train + len(test_users)))
    assert set(test_users) == set(range(n_train, n_train + len(test_users)))
    x = np.zeros((n_train, len(symptoms)), dtype=np.float32)
    for uid in range(n_train):
        x[uid, users[uid]] = 1.0
    y = np.zeros((n_train, len(herbs)), dtype=np.uint8)
    with (data_dir / "train_interactions.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            y[int(row["user_id"]), int(row["item_id"])] = 1
    xt = np.zeros((len(test_users), len(symptoms)), dtype=np.float32)
    test_ids = sorted(test_users)
    for r, uid in enumerate(test_ids):
        xt[r, test_users[uid]] = 1.0
    return x, y, xt, herbs, symptoms, test_ids


def macro_f1_at_5(scores: np.ndarray, y: np.ndarray):
    """Macro (per-prescription) F1@5 and diagnostics.

    Scores can be any real-valued utility matrix with higher = better. The
    denominator 5 + |G_u| is the official macro-F1 definition.
    """
    top = np.argpartition(-scores, 5, axis=1)[:, :5]
    hit = np.take_along_axis(y, top, axis=1).sum(axis=1)
    f1 = 2.0 * hit / (5.0 + y.sum(axis=1))
    return float(f1.mean()), float(hit.mean())
