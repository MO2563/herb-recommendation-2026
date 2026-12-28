"""Training-only empirical-Bayes symptom -> herb statistics.

This is an optional auxiliary ranker. It uses only the official training
labels and the supplied symptom sets. No test label, external prescription
dataset, or web answer is used.
"""
from __future__ import annotations

import collections
import numpy as np


def nb_prior(x_train, y_train, x_eval, lam: float = 12.0, temperature: float = 0.7) -> np.ndarray:
    """Naive-Bayes symptom evidence used as a smoothed posterior probability."""
    # IMPORTANT: y is stored compactly as uint8; cast before summing or counts
    # above 255 silently wrap around.  All statistics must accumulate in at
    # least float32/int64.
    cnt = y_train.sum(axis=0, dtype=np.float64)
    glob = (cnt + 0.5) / (len(y_train) + 1.0)
    base_logit = np.log(glob / (1.0 - glob))
    n_s = x_train.sum(axis=0)
    c = x_train.T @ y_train.astype(np.float32)
    cond = (c + lam * glob[None, :]) / (n_s[:, None] + lam)
    evidence = np.log(cond / (1.0 - cond)) - base_logit[None, :]
    lg = base_logit[None, :] + x_eval @ evidence
    z = np.clip(lg / temperature, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def exact_and_superset_counts(x_train, y_train, x_eval):
    """Return (exact-pattern counts, all-containing-superset counts).

    For a query symptom set S, superset counts aggregate training
    prescriptions whose symptom set contains S. Rows with no such training
    prescription are all zero. This is a backoff signal for unseen patterns.
    It is computed deterministically using Python-integer bitsets.
    """
    n_train, n_sym = x_train.shape
    n_eval, n_item = x_eval.shape[0], y_train.shape[1]
    train_sets = [tuple(np.flatnonzero(x_train[i]).tolist()) for i in range(n_train)]
    groups = collections.defaultdict(list)
    for i, s in enumerate(train_sets):
        groups[s].append(i)
    # per-symptom bitset over training row indices
    sb = [0] * n_sym
    for i, s in enumerate(train_sets):
        bit = 1 << i
        for ss in s:
            sb[int(ss)] |= bit
    exact = np.zeros((n_eval, n_item), dtype=np.float32)
    sup = np.zeros((n_eval, n_item), dtype=np.float32)
    cache_exact = {}
    cache_sup = {}
    for r in range(n_eval):
        s = tuple(np.flatnonzero(x_eval[r]).tolist())
        if s in cache_exact:
            exact[r] = cache_exact[s]
            sup[r] = cache_sup[s]
            continue
        idx = groups.get(s)
        if idx is not None:
            ec = y_train[idx].sum(axis=0, dtype=np.float32)
        else:
            ec = np.zeros(n_item, dtype=np.float32)
        mask = (1 << n_train) - 1
        for ss in s:
            mask &= sb[int(ss)]
        ids = []
        while mask:
            low = mask & -mask
            ids.append(low.bit_length() - 1)
            mask -= low
        sc = y_train[ids].sum(axis=0, dtype=np.float32) if ids else np.zeros(n_item, dtype=np.float32)
        cache_exact[s], cache_sup[s] = ec, sc
        exact[r], sup[r] = ec, sc
    return exact, sup


def count_score(x_train, y_train, x_eval, lam: float = 12.0, temperature: float = 0.7,
                pseudo_count: float = 25.0, strict_support_weight: float = 0.2) -> np.ndarray:
    """The validated empirical-Bayes utility: exact counts + backoff prior."""
    exact, sup = exact_and_superset_counts(x_train, y_train, x_eval)
    q = nb_prior(x_train, y_train, x_eval, lam=lam, temperature=temperature)
    return exact + strict_support_weight * (sup - exact) + pseudo_count * q
