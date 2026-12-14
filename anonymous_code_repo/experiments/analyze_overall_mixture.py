#!/usr/bin/env python3
"""Analyze how First/Retry composition changes Overall AUC interpretation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


MODEL_ORDER = ("DKT", "SAKT", "AKT", "SimpleKT")
DATASETS = ("bepkt", "codeworkout", "accoding")
SEEDS = (42, 123, 456)
ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = (
    ROOT / "results" / "current" / "source_intervention_retraining" / "context_200"
)
DEFAULT_OUTPUT = RESULT_ROOT / "overall_mixture_analysis_2026-09-06"
TARGET_KEYS = (
    "submission_id",
    "user_id",
    "label",
    "is_first_attempt",
    "is_repeat_attempt",
)
DEFAULT_VALIDATION_AUC_TOLERANCE = 0.002


def ensure_repo_import_path() -> None:
    """Make project modules importable when this file is run as a script."""

    root = str(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


ensure_repo_import_path()


def prepare_matplotlib_environment(output_dir: Path) -> Path:
    """Use a writable cache and a non-interactive backend for batch figures."""

    config_dir = output_dir / ".matplotlib"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(config_dir)
    os.environ["MPLBACKEND"] = "Agg"
    return config_dir


def merge_seed_scores(
    frames: Iterable[pd.DataFrame], seeds: Iterable[int]
) -> pd.DataFrame:
    """Pair identical targets across seeds and average their probabilities."""

    frames = tuple(frames)
    seeds = tuple(seeds)
    if len(frames) != len(seeds) or not frames:
        raise ValueError("frames and seeds must have the same non-zero length")
    merged: pd.DataFrame | None = None
    expected_ids: set[str] | None = None
    for frame, seed in zip(frames, seeds):
        required = set(TARGET_KEYS) | {"score"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Prediction file is missing columns: {sorted(missing)}")
        if frame["submission_id"].duplicated().any():
            raise ValueError(f"Duplicate submission_id in seed {seed}")
        ids = set(frame["submission_id"].astype(str))
        if expected_ids is None:
            expected_ids = ids
        elif ids != expected_ids:
            raise ValueError("Seed target set mismatch")
        score = frame[list(TARGET_KEYS) + ["score"]].copy()
        score["submission_id"] = score["submission_id"].astype(str)
        score = score.rename(columns={"score": f"score_{seed}"})
        merged = score if merged is None else merged.merge(
            score, on=list(TARGET_KEYS), how="inner", validate="one_to_one"
        )
    assert merged is not None
    if len(merged) != len(frames[0]):
        raise ValueError("Seed target set or metadata mismatch")
    merged["score"] = merged[[f"score_{seed}" for seed in seeds]].mean(axis=1)
    return merged


def summarize_target_composition(frame: pd.DataFrame, dataset: str) -> dict[str, object]:
    first, retry = _target_masks(frame)
    total = len(frame)
    return {
        "dataset": dataset,
        "students": int(frame["user_id"].nunique()),
        "all_targets": total,
        "first_targets": int(first.sum()),
        "retry_targets": int(retry.sum()),
        "first_share": float(first.mean()),
        "retry_share": float(retry.mean()),
    }


def _target_masks(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    first = frame["is_first_attempt"].eq(1).to_numpy()
    retry = frame["is_repeat_attempt"].eq(1).to_numpy()
    if np.any(first == retry):
        raise ValueError("Every target must be exactly one of First or Retry")
    return first, retry


def mix_weights(
    frame: pd.DataFrame,
    retry_share: float,
    student_multiplicities: Mapping[object, int] | None = None,
) -> np.ndarray:
    """Return target weights with exact requested First/Retry total mass.

    Student multiplicities implement a cluster-bootstrap draw.  Within each
    replicate, weights are renormalized separately for First and Retry so the
    requested target mixture remains exact.
    """

    if not 0.0 <= retry_share <= 1.0:
        raise ValueError("retry_share must lie in [0, 1]")
    first, retry = _target_masks(frame)
    base = np.ones(len(frame), dtype=float)
    if student_multiplicities is not None:
        base = frame["user_id"].map(student_multiplicities).fillna(0).to_numpy(float)
    weights = np.zeros(len(frame), dtype=float)
    for mask, mass in ((first, 1.0 - retry_share), (retry, retry_share)):
        denominator = float(base[mask].sum())
        if mass > 0 and denominator <= 0:
            raise ValueError("Bootstrap draw has no targets for a requested stratum")
        if denominator > 0:
            weights[mask] = base[mask] * mass / denominator
    return weights


def weighted_auc_for_mix(
    frame: pd.DataFrame,
    score_column: str,
    retry_share: float,
    student_multiplicities: Mapping[object, int] | None = None,
) -> float:
    weights = mix_weights(frame, retry_share, student_multiplicities)
    active = weights > 0
    if frame.loc[active, "label"].nunique() < 2:
        return float("nan")
    return float(
        roc_auc_score(
            frame.loc[active, "label"],
            frame.loc[active, score_column],
            sample_weight=weights[active],
        )
    )


def student_cluster_mixture_bootstrap(
    frame: pd.DataFrame,
    score_columns: Iterable[str],
    retry_shares: Iterable[float],
    replicates: int,
    random_seed: int,
) -> dict[str, np.ndarray]:
    """Bootstrap students once per replicate and reuse each draw for all models."""

    users = np.asarray(sorted(frame["user_id"].unique()))
    rng = np.random.default_rng(random_seed)
    shares = tuple(retry_shares)
    columns = tuple(score_columns)
    output = {
        column: np.full((len(shares), replicates), np.nan, dtype=float)
        for column in columns
    }
    for replicate in range(replicates):
        sampled = rng.choice(users, size=len(users), replace=True)
        unique, counts = np.unique(sampled, return_counts=True)
        multiplicities = dict(zip(unique.tolist(), counts.tolist()))
        for share_index, retry_share in enumerate(shares):
            for column in columns:
                try:
                    output[column][share_index, replicate] = weighted_auc_for_mix(
                        frame, column, retry_share, multiplicities
                    )
                except ValueError:
                    continue
    return output


def add_fixed_order_ranks(rows: pd.DataFrame) -> pd.DataFrame:
    """Rank descending AUC, breaking exact ties with the frozen model order."""

    ranked = rows.copy()
    order = {model: index for index, model in enumerate(MODEL_ORDER)}
    ranked["_model_order"] = ranked["model"].map(order)
    if ranked["_model_order"].isna().any():
        raise ValueError("Unknown model in ranking table")
    ranked = ranked.sort_values(
        ["dataset", "retry_share", "auc", "_model_order"],
        ascending=[True, True, False, True],
        kind="stable",
    )
    ranked["rank"] = ranked.groupby(["dataset", "retry_share"]).cumcount() + 1
    return ranked.drop(columns="_model_order").sort_index()


def select_models_from_validation(metrics: pd.DataFrame) -> pd.DataFrame:
    """Select one architecture per dataset and target using validation AUC only."""

    ranked = metrics.copy()
    order = {model: index for index, model in enumerate(MODEL_ORDER)}
    ranked["_model_order"] = ranked["model"].map(order)
    ranked = ranked.sort_values(
        ["dataset", "target_type", "auc", "_model_order"],
        ascending=[True, True, False, True],
        kind="stable",
    )
    selected = ranked.groupby(["dataset", "target_type"], as_index=False).first()
    return selected.rename(
        columns={"model": "selected_model", "auc": "validation_auc"}
    ).drop(columns="_model_order")


def bootstrap_auc_difference(
    frame: pd.DataFrame,
    *,
    candidate_score: str,
    reference_score: str,
    target_type: str,
    replicates: int,
    random_seed: int,
) -> dict[str, float | int]:
    """Compare two fixed models on one target type with student-cluster bootstrap."""

    if target_type not in {"First", "Retry", "Overall"}:
        raise ValueError("target_type must be First, Retry, or Overall")
    if target_type == "First":
        subset = frame[frame["is_first_attempt"].eq(1)].copy()
    elif target_type == "Retry":
        subset = frame[frame["is_repeat_attempt"].eq(1)].copy()
    else:
        subset = frame.copy()
    if subset["label"].nunique() < 2:
        raise ValueError("AUC difference requires both outcome classes")

    def score_difference(weights: np.ndarray | None = None) -> float:
        candidate = roc_auc_score(
            subset["label"], subset[candidate_score], sample_weight=weights
        )
        reference = roc_auc_score(
            subset["label"], subset[reference_score], sample_weight=weights
        )
        return float(candidate - reference)

    point = score_difference()
    users = np.asarray(sorted(subset["user_id"].unique()))
    rng = np.random.default_rng(random_seed)
    draws = []
    for _ in range(replicates):
        sampled = rng.choice(users, size=len(users), replace=True)
        unique, counts = np.unique(sampled, return_counts=True)
        multiplicities = dict(zip(unique.tolist(), counts.tolist()))
        weights = subset["user_id"].map(multiplicities).fillna(0).to_numpy(float)
        active = weights > 0
        if subset.loc[active, "label"].nunique() < 2:
            continue
        draws.append(score_difference(weights))
    if not draws:
        raise ValueError("No valid bootstrap replicate")
    return {
        "difference": point,
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "valid_replicates": len(draws),
    }


def bootstrap_grand_mean_effect(
    dataset_frames: Mapping[str, pd.DataFrame],
    *,
    models: Iterable[str],
    replicates: int,
    random_seed: int,
) -> dict[str, float | int]:
    """Bootstrap the equal-weight mean matched-minus-same AUC effect.

    Students are resampled within each dataset.  A dataset's student draw is
    shared across all architectures and both conditions, preserving their
    dependence instead of treating the 12 effects as independent signs.
    """

    models = tuple(models)

    def effects_for_counts(
        frame: pd.DataFrame, counts: Mapping[object, int] | None
    ) -> list[float] | None:
        retry = frame[frame["is_repeat_attempt"].eq(1)]
        weights = None
        if counts is not None:
            weights = retry["user_id"].map(counts).fillna(0).to_numpy(float)
            active = weights > 0
            if retry.loc[active, "label"].nunique() < 2:
                return None
        values = []
        for model in models:
            matched = roc_auc_score(
                retry["label"], retry[f"score_matched_{model}"], sample_weight=weights
            )
            same = roc_auc_score(
                retry["label"], retry[f"score_same_{model}"], sample_weight=weights
            )
            values.append(float(matched - same))
        return values

    point_effects = []
    for frame in dataset_frames.values():
        values = effects_for_counts(frame, None)
        if values is None:
            raise ValueError("Point estimate is undefined")
        point_effects.extend(values)

    rng = np.random.default_rng(random_seed)
    draws = []
    for _ in range(replicates):
        replicate_effects = []
        valid = True
        for frame in dataset_frames.values():
            retry = frame[frame["is_repeat_attempt"].eq(1)]
            users = np.asarray(sorted(retry["user_id"].unique()))
            sampled = rng.choice(users, size=len(users), replace=True)
            unique, counts = np.unique(sampled, return_counts=True)
            values = effects_for_counts(
                frame, dict(zip(unique.tolist(), counts.tolist()))
            )
            if values is None:
                valid = False
                break
            replicate_effects.extend(values)
        if valid:
            draws.append(float(np.mean(replicate_effects)))
    if not draws:
        raise ValueError("No valid grand-mean bootstrap replicate")
    return {
        "mean_effect": float(np.mean(point_effects)),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "valid_replicates": len(draws),
        "nonpositive_draws": int(np.sum(np.asarray(draws) <= 0)),
    }


def validate_checkpoint_identity(
    checkpoint: Mapping[str, object],
    *,
    model: str,
    seed: int,
    max_seq_len: int,
    protocol: str,
) -> None:
    expected = {
        "model": model,
        "seed": seed,
        "max_seq_len": max_seq_len,
        "training_intervention": "control",
        "sample_protocol": protocol,
    }
    for field, value in expected.items():
        if checkpoint.get(field) != value:
            raise ValueError(
                f"Checkpoint {field} mismatch: expected {value!r}, "
                f"got {checkpoint.get(field)!r}"
            )


def _condition_directory(condition: str) -> str | None:
    mapping = {
        "same": None,
        "control": "target_query_control",
        "matched": "matched_different_response_control",
    }
    if condition not in mapping:
        raise ValueError(f"Unknown condition: {condition}")
    return mapping[condition]


def prediction_path(
    result_root: Path, dataset: str, seed: int, model: str, condition: str
) -> Path:
    path = result_root / "all_targets" / dataset / f"seed_{seed}"
    condition_directory = _condition_directory(condition)
    if condition_directory:
        path = path / condition_directory
    return path / "models" / model.lower() / "retrained_predictions.csv"


def load_condition_matrix(
    result_root: Path, dataset: str, condition: str
) -> pd.DataFrame:
    matrix: pd.DataFrame | None = None
    for model in MODEL_ORDER:
        frames = [
            pd.read_csv(
                prediction_path(result_root, dataset, seed, model, condition),
                dtype={"submission_id": str},
            )
            for seed in SEEDS
        ]
        ensemble = merge_seed_scores(frames, SEEDS)
        score = ensemble[list(TARGET_KEYS) + ["score"]].rename(
            columns={"score": f"score_{model}"}
        )
        matrix = score if matrix is None else matrix.merge(
            score, on=list(TARGET_KEYS), how="inner", validate="one_to_one"
        )
        if len(matrix) != len(ensemble):
            raise ValueError(f"Model target set mismatch: {dataset}/{condition}/{model}")
    assert matrix is not None
    return matrix


def _validation_prediction_path(
    output_dir: Path, dataset: str, seed: int, model: str
) -> Path:
    return output_dir / "validation_predictions" / dataset / f"seed_{seed}" / f"{model.lower()}.csv"


def recover_validation_predictions(
    result_root: Path,
    output_dir: Path,
    device_name: str,
    force: bool,
    auc_tolerance: float = DEFAULT_VALIDATION_AUC_TOLERANCE,
) -> pd.DataFrame:
    """Run inference only from frozen Control checkpoints on validation targets."""

    import torch

    from experiments.run_intervention_aware_retraining import (
        CONFIGS,
        NeutralizedTargetDataset,
        make_loader,
        predict,
    )
    from src.pykt_source_models import build_source_attempt_model

    device = torch.device(device_name)
    audit_rows = []
    for dataset in DATASETS:
        events_raw = pd.read_csv(CONFIGS[dataset])
        prepared_events: pd.DataFrame | None = None
        frozen_mapping: dict[object, int] | None = None
        validation_dataset: NeutralizedTargetDataset | None = None
        for seed in SEEDS:
            control_root = (
                result_root / "all_targets" / dataset / f"seed_{seed}" / "target_query_control"
            )
            for model_name in MODEL_ORDER:
                output_path = _validation_prediction_path(
                    output_dir, dataset, seed, model_name
                )
                checkpoint_path = (
                    control_root / "checkpoints" / f"{model_name.lower()}_seed{seed}.pt"
                )
                metadata_path = (
                    control_root / "models" / model_name.lower() / "run_metadata.json"
                )
                checkpoint = torch.load(
                    checkpoint_path, map_location="cpu", weights_only=False
                )
                validate_checkpoint_identity(
                    checkpoint,
                    model=model_name,
                    seed=seed,
                    max_seq_len=200,
                    protocol="all_targets",
                )
                mapping = checkpoint.get("problem_mapping")
                if not isinstance(mapping, dict):
                    raise ValueError(f"Missing problem_mapping: {checkpoint_path}")
                if frozen_mapping is None:
                    frozen_mapping = mapping
                    prepared_events = events_raw.copy()
                    prepared_events["original_problem_id"] = prepared_events[
                        "problem_id"
                    ].astype(np.int64)
                    prepared_events["problem_id"] = prepared_events[
                        "original_problem_id"
                    ].map(frozen_mapping)
                    if prepared_events["problem_id"].isna().any():
                        raise ValueError(f"Checkpoint mapping does not cover {dataset}")
                    prepared_events["problem_id"] = prepared_events["problem_id"].astype(
                        np.int64
                    )
                    validation_dataset = NeutralizedTargetDataset(
                        prepared_events,
                        "val",
                        200,
                        "control",
                        "all_targets",
                    )
                elif mapping != frozen_mapping:
                    raise ValueError(f"Problem mapping changed across checkpoints: {dataset}")

                run_metadata = json.loads(metadata_path.read_text())
                if output_path.exists() and not force:
                    predictions = pd.read_csv(output_path, dtype={"submission_id": str})
                else:
                    assert validation_dataset is not None
                    model = build_source_attempt_model(
                        model_name,
                        len(frozen_mapping),
                        max_seq_len=200,
                        neutral_response_mode=checkpoint.get(
                            "neutral_response_mode", "interpolate"
                        ),
                    )
                    model.load_state_dict(checkpoint["state_dict"])
                    model.to(device)
                    recorded_batches = tuple(run_metadata.get("batch_sizes", (32, 16, 8)))
                    batch_sizes = tuple(
                        min(int(value), cap)
                        for value, cap in zip(recorded_batches, (256, 64, 8))
                    )
                    predictions = predict(
                        model,
                        make_loader(validation_dataset, False, batch_sizes),
                        device,
                    )
                    predictions["model"] = model_name
                    predictions["seed"] = seed
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    predictions.to_csv(output_path, index=False)
                    del model
                recovered_auc = float(
                    roc_auc_score(predictions["label"], predictions["score"])
                )
                reported_auc = float(run_metadata["best_val_auc"])
                parity = validation_auc_parity(
                    recovered_auc, reported_auc, auc_tolerance
                )
                audit_rows.append(
                    {
                        "dataset": dataset,
                        "model": model_name,
                        "seed": seed,
                        "validation_targets": len(predictions),
                        "validation_students": predictions["user_id"].nunique(),
                        "reported_best_val_auc": reported_auc,
                        "recovered_val_auc": recovered_auc,
                        "absolute_difference": parity["absolute_difference"],
                        "auc_tolerance": auc_tolerance,
                        "within_tolerance": parity["within_tolerance"],
                        "recovery_device": device_name,
                        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
                    }
                )
                print(
                    f"validation {dataset}/{model_name}/seed={seed}: "
                    f"auc={recovered_auc:.6f}, metadata={reported_auc:.6f}, "
                    f"abs_diff={parity['absolute_difference']:.6g}",
                    flush=True,
                )
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(output_dir / "validation_recovery_audit.csv", index=False)
    if not audit["within_tolerance"].all():
        failed = audit.loc[~audit["within_tolerance"]]
        raise RuntimeError(f"Validation recovery parity failed:\n{failed}")
    return audit


def validation_auc_parity(
    recovered_auc: float,
    reported_auc: float,
    tolerance: float,
) -> dict[str, float | bool]:
    """Assess checkpoint recovery while retaining the measured AUC drift."""

    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    difference = abs(float(recovered_auc) - float(reported_auc))
    return {
        "absolute_difference": difference,
        "within_tolerance": difference <= tolerance,
    }


def load_validation_matrix(output_dir: Path, dataset: str) -> pd.DataFrame:
    matrix: pd.DataFrame | None = None
    for model in MODEL_ORDER:
        frames = [
            pd.read_csv(
                _validation_prediction_path(output_dir, dataset, seed, model),
                dtype={"submission_id": str},
            )
            for seed in SEEDS
        ]
        ensemble = merge_seed_scores(frames, SEEDS)
        score = ensemble[list(TARGET_KEYS) + ["score"]].rename(
            columns={"score": f"score_{model}"}
        )
        matrix = score if matrix is None else matrix.merge(
            score, on=list(TARGET_KEYS), how="inner", validate="one_to_one"
        )
        if len(matrix) != len(ensemble):
            raise ValueError(f"Validation model target set mismatch: {dataset}/{model}")
    assert matrix is not None
    return matrix


def metric_rows(frame: pd.DataFrame, dataset: str) -> list[dict[str, object]]:
    selectors = {
        "Overall": np.ones(len(frame), dtype=bool),
        "First": frame["is_first_attempt"].eq(1).to_numpy(),
        "Retry": frame["is_repeat_attempt"].eq(1).to_numpy(),
    }
    rows = []
    for target_type, mask in selectors.items():
        subset = frame.loc[mask]
        for model in MODEL_ORDER:
            rows.append(
                {
                    "dataset": dataset,
                    "target_type": target_type,
                    "model": model,
                    "students": int(subset["user_id"].nunique()),
                    "targets": len(subset),
                    "auc": float(
                        roc_auc_score(subset["label"], subset[f"score_{model}"])
                    ),
                }
            )
    return rows


def plot_mixture_sensitivity(rows: pd.DataFrame, output_path: Path) -> None:
    prepare_matplotlib_environment(output_path.parent)
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    colors = {
        "DKT": "#1f4e79",
        "SAKT": "#6b7280",
        "AKT": "#b45309",
        "SimpleKT": "#7c3aed",
    }
    markers = {"DKT": "o", "SAKT": "s", "AKT": "^", "SimpleKT": "D"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=False)
    titles = {"bepkt": "BePKT", "codeworkout": "CodeWorkout", "accoding": "ACcoding"}
    for axis, dataset in zip(axes, DATASETS):
        subset = rows[rows["dataset"].eq(dataset)]
        for model in MODEL_ORDER:
            line = subset[subset["model"].eq(model)].sort_values("retry_share")
            axis.plot(
                line["retry_share"] * 100,
                line["auc"],
                color=colors[model],
                marker=markers[model],
                linewidth=1.8,
                markersize=4.5,
                label=model,
            )
        axis.set_title(titles[dataset], fontsize=11, fontweight="bold")
        axis.set_xlabel("Retry targets in evaluation set (%)")
        axis.grid(axis="y", color="#d1d5db", linewidth=0.6, alpha=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Reweighted Overall AUC")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=4,
        frameon=False,
    )
    fig.suptitle(
        "Overall AUC changes when the First/Retry mixture changes",
        y=0.995,
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.02,
        "Fixed held-out predictions; exact target-type reweighting; point estimates shown.",
        ha="center",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.86))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--random-seed", type=int, default=20260906)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--force-validation", action="store_true")
    parser.add_argument(
        "--validation-auc-tolerance",
        type=float,
        default=DEFAULT_VALIDATION_AUC_TOLERANCE,
        help="Maximum absolute AUC drift allowed when recovering checkpoints on another device",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    recover_validation_predictions(
        args.result_root,
        args.output_dir,
        args.device,
        args.force_validation,
        args.validation_auc_tolerance,
    )

    composition_rows = []
    mixture_rows = []
    validation_rows = []
    test_rows = []
    test_matrices: dict[str, pd.DataFrame] = {}
    validation_matrices: dict[str, pd.DataFrame] = {}
    shares = (0.2, 0.4, 0.5, 0.6, 0.8)
    for dataset_index, dataset in enumerate(DATASETS):
        test = load_condition_matrix(args.result_root, dataset, "control")
        validation = load_validation_matrix(args.output_dir, dataset)
        test_matrices[dataset] = test
        validation_matrices[dataset] = validation
        composition_rows.append(summarize_target_composition(test, dataset))
        validation_rows.extend(metric_rows(validation, dataset))
        test_rows.extend(metric_rows(test, dataset))

        score_columns = [f"score_{model}" for model in MODEL_ORDER]
        print(f"bootstrap mixture sensitivity: {dataset}", flush=True)
        draws = student_cluster_mixture_bootstrap(
            test,
            score_columns,
            shares,
            args.replicates,
            args.random_seed + dataset_index,
        )
        for share_index, retry_share in enumerate(shares):
            for model, column in zip(MODEL_ORDER, score_columns):
                valid = draws[column][share_index]
                valid = valid[~np.isnan(valid)]
                mixture_rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "retry_share": retry_share,
                        "auc": weighted_auc_for_mix(test, column, retry_share),
                        "ci_low": float(np.quantile(valid, 0.025)),
                        "ci_high": float(np.quantile(valid, 0.975)),
                        "valid_bootstrap_replicates": len(valid),
                    }
                )

    composition = pd.DataFrame(composition_rows)
    composition.to_csv(args.output_dir / "target_composition.csv", index=False)
    mixture = add_fixed_order_ranks(pd.DataFrame(mixture_rows))
    mixture.to_csv(args.output_dir / "overall_auc_mixture_sensitivity.csv", index=False)
    validation_metrics = pd.DataFrame(validation_rows)
    validation_metrics.to_csv(args.output_dir / "validation_auc_by_target.csv", index=False)
    test_metrics = pd.DataFrame(test_rows)
    test_metrics.to_csv(args.output_dir / "test_auc_by_target.csv", index=False)

    selected = select_models_from_validation(validation_metrics)
    selected.to_csv(args.output_dir / "validation_model_selection.csv", index=False)
    consequence_rows = []
    selection_detail_rows = []
    for dataset_index, dataset in enumerate(DATASETS):
        selected_dataset = selected[selected["dataset"].eq(dataset)]
        overall_model = selected_dataset.loc[
            selected_dataset["target_type"].eq("Overall"), "selected_model"
        ].iloc[0]
        test = test_matrices[dataset]
        for _, selection in selected_dataset.iterrows():
            model = selection["selected_model"]
            test_lookup = test_metrics[
                test_metrics["dataset"].eq(dataset)
                & test_metrics["model"].eq(model)
            ].set_index("target_type")["auc"]
            selection_detail_rows.append(
                {
                    "dataset": dataset,
                    "selection_basis": selection["target_type"],
                    "selected_model": model,
                    "validation_selection_auc": selection["validation_auc"],
                    "test_overall_auc": test_lookup["Overall"],
                    "test_first_auc": test_lookup["First"],
                    "test_retry_auc": test_lookup["Retry"],
                }
            )
        for target_offset, target_type in enumerate(("First", "Retry")):
            target_model = selected_dataset.loc[
                selected_dataset["target_type"].eq(target_type), "selected_model"
            ].iloc[0]
            comparison = bootstrap_auc_difference(
                test,
                candidate_score=f"score_{target_model}",
                reference_score=f"score_{overall_model}",
                target_type=target_type,
                replicates=args.replicates,
                random_seed=args.random_seed + 100 + dataset_index * 2 + target_offset,
            )
            consequence_rows.append(
                {
                    "dataset": dataset,
                    "target_type": target_type,
                    "overall_selected_model": overall_model,
                    "target_selected_model": target_model,
                    "test_auc_difference_target_minus_overall_selection": comparison[
                        "difference"
                    ],
                    "ci_low": comparison["ci_low"],
                    "ci_high": comparison["ci_high"],
                    "valid_bootstrap_replicates": comparison["valid_replicates"],
                }
            )
    pd.DataFrame(selection_detail_rows).to_csv(
        args.output_dir / "model_selection_test_performance.csv", index=False
    )
    pd.DataFrame(consequence_rows).to_csv(
        args.output_dir / "model_selection_consequences.csv", index=False
    )

    paired_frames = {}
    for dataset in DATASETS:
        same = load_condition_matrix(args.result_root, dataset, "same")
        matched = load_condition_matrix(args.result_root, dataset, "matched")
        renamed_same = same.rename(
            columns={f"score_{model}": f"score_same_{model}" for model in MODEL_ORDER}
        )
        renamed_matched = matched.rename(
            columns={
                f"score_{model}": f"score_matched_{model}" for model in MODEL_ORDER
            }
        )
        paired_frames[dataset] = renamed_same.merge(
            renamed_matched,
            on=list(TARGET_KEYS),
            how="inner",
            validate="one_to_one",
        )
        if len(paired_frames[dataset]) != len(same):
            raise ValueError(f"Condition target set mismatch: {dataset}")
    print("bootstrap grand mean E_same", flush=True)
    grand_mean = bootstrap_grand_mean_effect(
        paired_frames,
        models=MODEL_ORDER,
        replicates=args.replicates,
        random_seed=args.random_seed + 500,
    )
    pd.DataFrame([grand_mean]).to_csv(
        args.output_dir / "grand_mean_same_history_effect.csv", index=False
    )

    figure_path = (
        ROOT
        / "docs"
        / "paper"
        / "assets"
        / "tlt_v0.6"
        / "figure_overall_auc_mixture_sensitivity.png"
    )
    plot_mixture_sensitivity(mixture, figure_path)
    (args.output_dir / "analysis_config.json").write_text(
        json.dumps(
            {
                "result_root": str(args.result_root),
                "formal_source": "pyKT source-model context_200 only",
                "datasets": DATASETS,
                "models": MODEL_ORDER,
                "seeds": SEEDS,
                "retry_shares": shares,
                "bootstrap_replicates": args.replicates,
                "bootstrap_unit": "student within dataset",
                "mixture_method": (
                    "student-cluster bootstrap with First/Retry weights normalized "
                    "to the requested target shares in every replicate"
                ),
                "validation_selection": (
                    "ensemble validation predictions recovered from frozen Control "
                    "checkpoints; fixed tie order DKT, SAKT, AKT, SimpleKT"
                ),
                "figure": str(figure_path.relative_to(ROOT)),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(composition.to_string(index=False), flush=True)
    print(pd.DataFrame(selection_detail_rows).to_string(index=False), flush=True)
    print(pd.DataFrame(consequence_rows).to_string(index=False), flush=True)
    print(grand_mean, flush=True)
    print(f"wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
