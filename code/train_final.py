"""Train one deterministic ensemble member for the herb recommendation task.

By default this trains on the first 21,610 official training prescriptions and
reports macro F1@5 on the last 5,402 (chronological holdout).  With ``--full``
it trains on all 27,012 training prescriptions and writes test logits for the
official 6,753 test rows.  Labels are used only for training prescriptions.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset import load_official, macro_f1_at_5
from model import SymptomMLP

ROOT = HERE.parent


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def predict_logits(model: torch.nn.Module, x: torch.Tensor, batch_size: int = 2048) -> np.ndarray:
    was_training = model.training
    model.eval()
    chunks = []
    for st in range(0, len(x), batch_size):
        chunks.append(model(x[st : st + batch_size]))
    model.train(was_training)
    return torch.cat(chunks, dim=0).float().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=4000)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--hidden", type=str, default="768,512")
    ap.add_argument("--dropout", type=float, default=0.35)
    ap.add_argument("--input-dropout", type=float, default=0.0)
    ap.add_argument("--norm", choices=["layernorm", "batchnorm", "none"], default="layernorm")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--schedule-epochs", type=int, default=0,
                    help="cosine horizon (default=epochs); can exceed epochs when stopping early")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--weight-power", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(args.seed)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    X, Y, XT, herbs, symptoms, test_ids = load_official(args.data_dir)

    # Chronological split mirrors the supplied 8:2 train/test ordering.
    val_ids = np.arange(21610, len(X))
    train_ids = np.arange(len(X)) if args.full else np.arange(21610)
    xt = torch.from_numpy(X[train_ids]).to(device)
    yt = torch.from_numpy(Y[train_ids]).to(device=device, dtype=torch.float32)
    sample_w = None
    if args.weight_power != 0:
        cards = Y[train_ids].sum(axis=1).astype(np.float32)
        sample_w = torch.from_numpy((1.0 / (5.0 + cards)) ** args.weight_power).float().to(device)
        sample_w = sample_w / sample_w.mean()

    hidden = tuple(int(v) for v in args.hidden.split(",") if v)
    model = SymptomMLP(X.shape[1], Y.shape[1], hidden, args.dropout, args.norm, args.input_dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    schedule_epochs = args.schedule_epochs if args.schedule_epochs > 0 else args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=schedule_epochs, eta_min=args.lr * 0.02)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(train_ids))
        total = 0.0
        for st in range(0, len(train_ids), args.batch_size):
            idx = perm[st : st + args.batch_size]
            logits = model(xt[idx])
            per_row = F.binary_cross_entropy_with_logits(logits, yt[idx], reduction="none").mean(dim=1)
            loss = per_row.mean() if sample_w is None else (per_row * sample_w[idx]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        scheduler.step()
        rec = {"epoch": epoch, "loss": total / len(train_ids)}
        if not args.full:
            val_logits = predict_logits(model, torch.from_numpy(X[val_ids]).to(device))
            f1, hits = macro_f1_at_5(val_logits, Y[val_ids])
            rec.update({"val_f1": f1, "val_hits": hits})
        history.append(rec)
        if epoch == 1 or epoch == args.epochs or epoch % 5 == 0:
            print(json.dumps({k: round(v, 6) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)

    meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    meta.update({"device": str(device), "torch": torch.__version__, "numpy": np.__version__, "train_rows": len(train_ids)})
    torch.save({"state_dict": model.state_dict(), "args": meta}, args.out / "model.pt")
    if args.full:
        test_logits = predict_logits(model, torch.from_numpy(XT).to(device))
        assert test_logits.shape == (len(test_ids), len(herbs)) and np.isfinite(test_logits).all()
        np.save(args.out / "test_logits.npy", test_logits)
        np.save(args.out / "test_ids.npy", np.asarray(test_ids, dtype=np.int64))
    else:
        val_logits = predict_logits(model, torch.from_numpy(X[val_ids]).to(device))
        f1, hits = macro_f1_at_5(val_logits, Y[val_ids])
        np.save(args.out / "val_logits.npy", val_logits)
        print("FINAL_VAL", args.seed, args.epochs, round(f1, 6), round(hits, 5), flush=True)
    (args.out / "train_meta.json").write_text(
        json.dumps({"args": meta, "history": history, "seconds": time.time() - t0}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("DONE", args.out, "seconds", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
