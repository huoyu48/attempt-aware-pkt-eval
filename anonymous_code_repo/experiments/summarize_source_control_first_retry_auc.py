#!/usr/bin/env python3
"""Summarize control-model AUC separately for First and Retry targets."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = (
    ROOT / "results" / "current" / "source_intervention_retraining" / "context_200"
)
SEEDS = (42, 123, 456)
DATASETS = ("bepkt", "codeworkout", "accoding")
MODELS = ("DKT", "SAKT", "AKT", "SimpleKT")
KEYS = ["submission_id", "user_id", "label", "is_first_attempt", "is_repeat_attempt"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=RESULT_ROOT / "summary"
    )
    return parser.parse_args()


def control_path(dataset: str, seed: int, model: str) -> Path:
    return (
        RESULT_ROOT
        / "all_targets"
        / dataset
        / f"seed_{seed}"
        / "target_query_control"
        / "models"
        / model.lower()
        / "retrained_predictions.csv"
    )


def load_ensemble(dataset: str, model: str) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for seed in SEEDS:
        path = control_path(dataset, seed, model)
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, dtype={"submission_id": str})
        score = frame[KEYS + ["score"]].rename(columns={"score": f"score_{seed}"})
        if merged is None:
            merged = score
        else:
            merged = merged.merge(score, on=KEYS, how="inner", validate="one_to_one")
        if len(merged) != len(frame):
            raise ValueError(f"Seed pairing lost targets: {dataset}/{model}/seed={seed}")
    assert merged is not None
    merged["score"] = merged[[f"score_{seed}" for seed in SEEDS]].mean(axis=1)
    return merged


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            ensemble = load_ensemble(dataset, model)
            for target_type, column in (("First", "is_first_attempt"), ("Retry", "is_repeat_attempt")):
                subset = ensemble[ensemble[column].eq(1)]
                rows.append({
                    "protocol": "all_targets",
                    "dataset": dataset,
                    "model": model,
                    "target_type": target_type,
                    "students": int(subset["user_id"].nunique()),
                    "targets": len(subset),
                    "auc": float(roc_auc_score(subset["label"], subset["score"])),
                    "seed_count": len(SEEDS),
                })

    result = pd.DataFrame(rows)
    csv_path = args.output_dir / "source_control_first_retry_auc_all_targets.csv"
    md_path = args.output_dir / "source_control_first_retry_auc_all_targets.md"
    result.to_csv(csv_path, index=False)
    md_path.write_text(result.to_markdown(index=False), encoding="utf-8")
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
