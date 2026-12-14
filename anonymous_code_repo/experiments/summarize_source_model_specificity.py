#!/usr/bin/env python3
"""Summarize three-seed source-model specificity with student-level CIs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
# Formal results are restricted to the source-model 200-submission context.
RESULT_ROOT = (
    ROOT / "results" / "current" / "source_intervention_retraining" / "context_200"
)
# Formal pyKT source-model rebuild v2 uses these three independent initializations.
SEEDS = (42, 123, 456)
DATASETS = ("bepkt", "codeworkout", "accoding")
MODELS = ("DKT", "SAKT", "AKT", "SimpleKT")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocols", nargs="+", choices=["all_targets", "strict_equal_match"],
        default=["all_targets"],
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=26072026)
    parser.add_argument(
        "--output-dir", type=Path, default=RESULT_ROOT / "summary"
    )
    return parser.parse_args()


def prediction_path(
    protocol: str, dataset: str, seed: int, variant: str, model: str
) -> Path:
    base = RESULT_ROOT / protocol / dataset / f"seed_{seed}"
    if variant == "control":
        base = base / "target_query_control"
    elif variant == "matched":
        base = base / "matched_different_response_control"
    return base / "models" / model.lower() / "retrained_predictions.csv"


def load_ensemble(protocol: str, dataset: str, model: str) -> pd.DataFrame:
    seed_frames = []
    keys = ["submission_id", "user_id", "label"]
    metadata = [
        "problem_id", "is_first_attempt", "is_repeat_attempt",
        "is_consecutive_retry", "is_revisit", "same_history_count",
        "available_different_history_count", "matched_control_count",
        "matched_control_fraction", "is_fully_count_matched",
        "unmatched_history_count", "matched_distance_mean",
        "matched_distance_max",
    ]
    for seed in SEEDS:
        variants = {}
        for variant in ("control", "same", "matched"):
            path = prediction_path(protocol, dataset, seed, variant, model)
            if not path.exists():
                raise FileNotFoundError(path)
            frame = pd.read_csv(path, dtype={"submission_id": str})
            variants[variant] = frame
        reference = variants["control"][keys + metadata].copy()
        for variant, frame in variants.items():
            score = frame[keys + ["score"]].rename(columns={"score": f"score_{variant}"})
            reference = reference.merge(
                score, on=keys, how="inner", validate="one_to_one"
            )
        expected = min(len(frame) for frame in variants.values())
        if len(reference) != expected:
            raise ValueError(
                f"Prediction pairing lost targets: {protocol}/{dataset}/{model}/seed={seed}"
            )
        reference["seed"] = seed
        seed_frames.append(reference)

    stacked = pd.concat(seed_frames, ignore_index=True)
    ensemble_columns = [column for column in stacked if column.startswith("score_")]
    aggregation = {column: "mean" for column in ensemble_columns}
    aggregation.update({column: "first" for column in metadata})
    ensemble = stacked.groupby(keys, as_index=False).agg(aggregation)
    ensemble["seed_count"] = len(SEEDS)
    if protocol == "strict_equal_match" and not ensemble["is_fully_count_matched"].eq(1).all():
        raise ValueError(f"Strict protocol contains unmatched targets: {dataset}/{model}")
    return ensemble


def metric_values(frame: pd.DataFrame, score: str) -> dict[str, float]:
    clipped = frame[score].clip(1e-7, 1 - 1e-7)
    labels = frame["label"]
    return {
        "auc": float(roc_auc_score(labels, clipped)),
        "auprc": float(average_precision_score(labels, clipped)),
        "nll": float(log_loss(labels, clipped, labels=[0, 1])),
        "brier": float(np.mean((clipped - labels) ** 2)),
    }


def specificity(frame: pd.DataFrame) -> dict[str, float]:
    same = metric_values(frame, "score_same")
    matched = metric_values(frame, "score_matched")
    return {metric: same[metric] - matched[metric] for metric in same}


def student_bootstrap_auc(
    frame: pd.DataFrame, replicates: int, seed: int
) -> tuple[float, float, int]:
    students = frame["user_id"].drop_duplicates().to_numpy()
    groups = {student: group for student, group in frame.groupby("user_id", sort=False)}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        sampled = rng.choice(students, size=len(students), replace=True)
        bootstrap = pd.concat([groups[student] for student in sampled], ignore_index=True)
        if bootstrap["label"].nunique() < 2:
            continue
        values.append(specificity(bootstrap)["auc"])
    if not values:
        return np.nan, np.nan, 0
    return (
        float(np.quantile(values, 0.025)),
        float(np.quantile(values, 0.975)),
        len(values),
    )


def seed_direction_counts(
    protocol: str, dataset: str, model: str
) -> tuple[int, float, float]:
    effects = []
    for seed in SEEDS:
        same = pd.read_csv(
            prediction_path(protocol, dataset, seed, "same", model),
            dtype={"submission_id": str},
        )
        matched = pd.read_csv(
            prediction_path(protocol, dataset, seed, "matched", model),
            dtype={"submission_id": str},
        )
        keys = ["submission_id", "user_id", "label"]
        paired = same[keys + ["is_repeat_attempt", "score"]].merge(
            matched[keys + ["score"]], on=keys, suffixes=("_same", "_matched"),
            validate="one_to_one",
        )
        paired = paired[paired["is_repeat_attempt"].eq(1)]
        effects.append(specificity(paired)["auc"])
    values = np.asarray(effects)
    return int(np.sum(values < 0)), float(values.mean()), float(values.std(ddof=1))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    counter = 0
    for protocol in args.protocols:
        for dataset in DATASETS:
            for model in MODELS:
                ensemble = load_ensemble(protocol, dataset, model)
                retry = ensemble[ensemble["is_repeat_attempt"].eq(1)].copy()
                effect = specificity(retry)
                low, high, valid = student_bootstrap_auc(
                    retry, args.bootstrap_replicates, args.bootstrap_seed + counter
                )
                negative_seeds, seed_mean, seed_std = seed_direction_counts(
                    protocol, dataset, model
                )
                rows.append({
                    "protocol": protocol,
                    "dataset": dataset,
                    "model": model,
                    "students": int(retry["user_id"].nunique()),
                    "retry_targets": len(retry),
                    "specificity_auc": effect["auc"],
                    "specificity_auc_ci_low": low,
                    "specificity_auc_ci_high": high,
                    "specificity_auprc": effect["auprc"],
                    "specificity_nll": effect["nll"],
                    "specificity_brier": effect["brier"],
                    "bootstrap_replicates": valid,
                    "negative_seeds": negative_seeds,
                    "seed_effect_mean": seed_mean,
                    "seed_effect_std": seed_std,
                    "fully_matched_target_share": float(
                        retry["is_fully_count_matched"].mean()
                    ),
                    "matched_control_fraction_mean": float(
                        retry["matched_control_fraction"].mean()
                    ),
                    "same_history_k_median": float(
                        retry["same_history_count"].median()
                    ),
                    "same_history_k_p90": float(
                        retry["same_history_count"].quantile(0.9)
                    ),
                    "matched_distance_mean_median": float(
                        retry["matched_distance_mean"].median()
                    ),
                    "matched_distance_max_p90": float(
                        retry["matched_distance_max"].quantile(0.9)
                    ),
                })
                counter += 1
                print(
                    f"{protocol} {dataset} {model}: {effect['auc']:+.4f} "
                    f"[{low:+.4f}, {high:+.4f}]",
                    flush=True,
                )
    result = pd.DataFrame(rows)
    protocol_tag = "__".join(args.protocols)
    result.to_csv(
        args.output_dir / f"source_specificity_student_bootstrap_{protocol_tag}.csv",
        index=False,
    )
    (args.output_dir / f"source_specificity_student_bootstrap_{protocol_tag}.md").write_text(
        result.to_markdown(index=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
