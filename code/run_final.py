"""Reproduce the final ensemble end-to-end from the supplied official data.

For each job in configs/final_plan.json this trains a fresh MLP on all 27,012
training prescriptions, predicts the 6,753 official test rows, then averages
model probabilities and writes artifacts/submission.csv in one deterministic
pass. Already-finished jobs are skipped unless --force is supplied.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    root = args.root.resolve()
    plan = json.loads((root / "configs" / "final_plan.json").read_text(encoding="utf-8"))
    py = sys.executable
    logs = root / "artifacts" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    members = []
    for job in plan["jobs"]:
        spec = plan["configs"][job["config"]]
        out = root / "artifacts" / "final_models" / job["id"]
        logits = out / "test_logits.npy"
        if args.force or not logits.exists():
            cmd = [py, str(root / "code" / "train_final.py"), "--data-dir", str(root / "data"),
                   "--out", str(out), "--full", "--seed", str(job["seed"]), "--epochs", str(job["epochs"]),
                   "--schedule-epochs", str(spec.get("schedule_epochs", job["epochs"])),
                   "--hidden", ",".join(str(v) for v in spec["hidden"]), "--dropout", str(spec["dropout"]),
                   "--input-dropout", str(spec.get("input_dropout", 0.0)), "--norm", spec.get("norm", "layernorm"),
                   "--wd", str(spec["weight_decay"]), "--lr", str(spec["lr"]), "--batch-size", str(spec["batch_size"]),
                   "--weight-power", str(spec.get("weight_power", 0.0))]
            print("TRAIN", job["id"], flush=True)
            with (logs / (job["id"] + ".log")).open("w", encoding="utf-8") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        else:
            print("REUSE", job["id"], flush=True)
        assert logits.is_file()
        model_path = out / "model.pt"
        members.append({
            "id": job["id"],
            "logits": str(logits.relative_to(root)).replace("\\", "/"),
            "model": str(model_path.relative_to(root)).replace("\\", "/"),
            "weight": float(job.get("weight", 1.0)),
        })
    manifest = {
        "schema": "herb2026.ensemble.v1",
        "description": "Average sigmoid probabilities from independently trained, deterministic symptom-MLP members; optional small count-model prior.",
        "members": members,
        "count_weight": float(plan.get("count_weight", 0.0)),
        "count_lam": float(plan.get("count_lam", 12.0)),
        "count_temperature": float(plan.get("count_temperature", 0.7)),
        "count_pseudo": float(plan.get("count_pseudo", 25.0)),
        "count_strict": float(plan.get("count_strict", 0.2)),
    }
    misc = root / "artifacts" / "misc"
    misc.mkdir(parents=True, exist_ok=True)
    (root / "artifacts" / "ensemble_config.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    # Copy the canonical ordered test IDs written by the first member.
    import shutil
    shutil.copyfile(root / "artifacts" / "final_models" / plan["jobs"][0]["id"] / "test_ids.npy", root / "artifacts" / "test_ids.npy")
    t0 = time.time()
    subprocess.run([py, str(root / "code" / "predict_final.py"), "--root", str(root)], check=True)
    print("DONE members", len(members), "seconds", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
