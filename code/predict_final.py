"""Generate the final submission from automatically produced ensemble logits.

No prediction file is edited by hand. The CSV is written in one pass from the
ranked ensemble utility matrix. Top-5 ties are broken by ascending item ID.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from count_model import count_score


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def row_zscore(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean(axis=1, keepdims=True)) / (a.std(axis=1, keepdims=True) + 1e-12)


def write_submission(path: Path, user_ids: list[int], ranked_items: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "item_ids"])
        for uid, items in zip(user_ids, ranked_items):
            if len(items) != 5 or len(set(int(i) for i in items)) != 5:
                raise ValueError("each row must contain five distinct item IDs")
            w.writerow([int(uid), json.dumps([int(i) for i in items], separators=(",", ":"))])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--no-count", action="store_true")
    args = ap.parse_args()
    root = args.root.resolve()
    cfg = json.loads((root / "artifacts" / "ensemble_config.json").read_text(encoding="utf-8"))
    output = args.output or (root / "artifacts" / "submission.csv")
    test_ids = np.load(root / "artifacts" / "test_ids.npy").astype(int).tolist()
    assert test_ids == list(range(27012, 33765))
    # Model probabilities are averaged; expected hit utility is monotone in this mean.
    # The release copy contains the already-averaged probability tensor (small).
    # A training workspace also has per-member logits and regenerates it here.
    prob_path = root / "artifacts" / "ensemble_mean_probability.npy"
    logits_paths = [root / member["logits"] for member in cfg["members"]]
    if all(p.is_file() for p in logits_paths):
        p_sum = None
        total_w = 0.0
        for member in cfg["members"]:
            logits = np.load(root / member["logits"]).astype(np.float64)
            assert logits.shape == (6753, 805) and np.isfinite(logits).all()
            p = sigmoid(logits)
            w = float(member.get("weight", 1.0))
            p_sum = w * p if p_sum is None else p_sum + w * p
            total_w += w
        assert p_sum is not None and total_w > 0
        p_mean = p_sum / total_w
        np.save(prob_path, p_mean.astype(np.float32))
    else:
        assert prob_path.is_file(), "per-member logits are absent and ensemble_mean_probability.npy is missing"
        p_mean = np.load(prob_path).astype(np.float64)
        assert p_mean.shape == (6753, 805) and np.isfinite(p_mean).all()
    mlp_utility = np.log(np.maximum(p_mean, 1e-300))
    score = row_zscore(mlp_utility)
    count_weight = 0.0 if args.no_count else float(cfg.get("count_weight", 0.0))
    if count_weight > 0:
        import sys
        sys.path.insert(0, str(root / "code"))
        from dataset import load_official
        X, Y, XT, herbs, symptoms, ids = load_official(root / "data")
        assert ids == test_ids
        aux = count_score(X, Y, XT, lam=float(cfg.get("count_lam", 12.0)), temperature=float(cfg.get("count_temperature", 0.7)),
                          pseudo_count=float(cfg.get("count_pseudo", 25.0)), strict_support_weight=float(cfg.get("count_strict", 0.2)))
        score = score + count_weight * row_zscore(aux)
    score32 = np.asarray(score, dtype=np.float32)
    np.save(root / "artifacts" / "final_scores.npy", score32)
    # Rank exactly the persisted float32 utility so the independent audit
    # reproduces identical IDs without relying on higher-precision in-memory data.
    ranked = np.argsort(-score32.astype(np.float64), axis=1, kind="stable")[:, :5]
    write_submission(output, test_ids, ranked)
    print("wrote", output, "rows", len(test_ids), "members", len(cfg["members"]), "count_weight", count_weight)


if __name__ == "__main__":
    main()
