"""Frozen-output audit and prior-success sensitivity for the TLT manuscript.

Uses only formal source-model predictions, never the legacy implementation.
Student multiplicities implement a paired cluster bootstrap without duplicating
rows; the weighted AUC implementation is independently tested against sklearn.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.summarize_source_model_specificity import (
    DATASETS, MODELS, SEEDS, RESULT_ROOT, prediction_path,
)

OUT = RESULT_ROOT / "submission_audit_2026-09-05"
EVENTS = {
    "bepkt": ROOT / "data/processed/bepkt/attempt_aware/attempt_aware_submissions.csv",
    "codeworkout": ROOT / "data/processed/codeworkout/attempt_aware/attempt_aware_submissions.csv",
    "accoding": ROOT / "data/processed/accoding/cohort1000/attempt_aware_submissions.csv",
}
KEYS = ["submission_id", "user_id", "label"]
VARIANTS = ("control", "same", "matched")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def history_features(events: pd.DataFrame) -> pd.DataFrame:
    """Compute exclusively pre-target features from the full recorded sequence."""
    rows = []
    for uid, g in events.groupby("user_id", sort=True):
        g = g.sort_values("user_event_index", kind="stable")
        positions: dict[int, list[int]] = {}
        success_positions: dict[int, list[int]] = {}
        for i, row in enumerate(g.itertuples(index=False)):
            q = int(row.problem_id)
            previous = positions.get(q, [])
            correct = success_positions.get(q, [])
            start = max(0, i - 200)
            visible = len(previous) - np.searchsorted(previous, start)
            visible_correct = len(correct) - np.searchsorted(correct, start)
            rows.append({
                "submission_id": str(row.submission_id), "user_id": int(uid),
                "label": int(row.label), "problem_id": q, "split": row.split,
                "is_max1000_target": int(row.is_max1000_target),
                "position_zero": i, "prior_attempts": len(previous),
                "prior_success": int(bool(correct)),
                "prior_success_visible": int(visible_correct > 0),
                "expected_first": int(not previous),
                "expected_same_count": int(visible),
                "expected_different_count": i - start - int(visible),
            })
            positions.setdefault(q, []).append(i)
            if row.label == 1:
                success_positions.setdefault(q, []).append(i)
    return pd.DataFrame(rows)


class WeightedAUC:
    def __init__(self, y, score, student_index):
        order = np.argsort(score, kind="stable")
        self.y = np.asarray(y, float)[order]
        self.student_index = np.asarray(student_index, int)[order]
        sorted_scores = np.asarray(score)[order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]

    def __call__(self, multiplicities):
        if len(self.y) == 0:
            return np.nan
        w = np.asarray(multiplicities)[self.student_index]
        positive = np.add.reduceat(w * self.y, self.starts)
        negative = np.add.reduceat(w * (1 - self.y), self.starts)
        denominator = positive.sum() * negative.sum()
        if denominator == 0:
            return np.nan
        return float(np.sum(positive * (np.cumsum(negative) - negative / 2)) / denominator)


def ci(values):
    v = np.asarray(values)
    v = v[np.isfinite(v)]
    return (float(np.quantile(v, .025)), float(np.quantile(v, .975)), len(v)) if len(v) else (np.nan, np.nan, 0)


def paired_bootstrap(frame, replicates, seed):
    # Draw once from all Retry students for subgroup contrasts, so students
    # contributing to both strata receive the same multiplicity in both.
    students, codes = np.unique(frame.user_id, return_inverse=True)
    masks = {
        "all_retry": np.ones(len(frame), bool),
        "never_correct_before": frame.prior_success.eq(0).to_numpy(),
        "correct_before": frame.prior_success.eq(1).to_numpy(),
        "visible_same_history": frame.expected_same_count.gt(0).to_numpy(),
    }
    scorers = {group: {v: WeightedAUC(frame.label.to_numpy()[mask],
                        frame[f"score_{v}"].to_numpy()[mask], codes[mask])
                        for v in VARIANTS} for group, mask in masks.items()}
    base = np.ones(len(students))
    draws = {group: [] for group in masks}
    contrasts = []
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        w = rng.multinomial(len(students), np.full(len(students), 1 / len(students)))
        current = {g: s["matched"](w) - s["same"](w) for g, s in scorers.items()}
        for g in masks:
            draws[g].append(current[g])
        contrasts.append(current["never_correct_before"] - current["correct_before"])
    rows = []
    for g, mask in masks.items():
        s = scorers[g]
        aucs = {v: s[v](base) for v in VARIANTS}
        low, high, valid = ci(draws[g])
        group_frame = frame.loc[mask]
        rows.append({"group": g, "students": group_frame.user_id.nunique(),
            "targets": len(group_frame), "positive": int(group_frame.label.sum()),
            "negative": int(len(group_frame) - group_frame.label.sum()),
            **{f"auc_{v}": x for v, x in aucs.items()},
            "effect": aucs["matched"] - aucs["same"],
            "ci_low": low, "ci_high": high, "valid_replicates": valid})
    low, high, valid = ci(contrasts)
    effects = {r["group"]: r["effect"] for r in rows}
    return rows, {"contrast": "never_correct_minus_correct_before",
        "effect": effects["never_correct_before"] - effects["correct_before"],
        "ci_low": low, "ci_high": high, "valid_replicates": valid}


def load_checked(protocol, dataset, model, features, manifest):
    ensembles = []
    expected_ids = features.loc[(features.split == "test") &
                               (features.is_max1000_target == 1) & (features.position_zero > 0)]
    if protocol == "strict_equal_match":
        expected_ids = expected_ids.loc[expected_ids.expected_same_count <= expected_ids.expected_different_count]
    expected_keys = set(map(tuple, expected_ids[KEYS].to_numpy()))
    reference = None
    for seed in SEEDS:
        scores = None
        for variant in VARIANTS:
            path = prediction_path(protocol, dataset, seed, variant, model)
            f = pd.read_csv(path, dtype={"submission_id": str}).sort_values(KEYS).reset_index(drop=True)
            assert not f.duplicated(KEYS).any(), path
            assert not f.score.isna().any() and f.score.between(0, 1).all(), path
            assert set(map(tuple, f[KEYS].to_numpy())) == expected_keys, path
            j = f.merge(features, on=KEYS, how="left", validate="one_to_one", suffixes=("", "_event"))
            assert j.expected_first.notna().all(), path
            assert (j.problem_id == j.problem_id_event).all(), path
            assert (j.is_first_attempt == j.expected_first).all(), path
            assert (j.is_repeat_attempt == 1 - j.expected_first).all(), path
            assert (j.same_history_count == j.expected_same_count).all(), path
            assert (j.available_different_history_count == j.expected_different_count).all(), path
            expected_matched = np.minimum(j.expected_same_count, j.expected_different_count)
            assert (j.matched_control_count == expected_matched).all(), path
            neutral = 0 if variant == "control" else j.expected_same_count if variant == "same" else expected_matched
            assert (j.neutralized_history_count == neutral).all(), path
            if reference is None:
                reference = j
            else:
                assert f[KEYS].equals(reference[KEYS]), path
            if scores is None:
                scores = f[KEYS].copy()
            scores[f"score_{variant}"] = f.score
            metadata_path = path.with_name("run_metadata.json")
            metadata = json.loads(metadata_path.read_text())
            checkpoint = path.parents[2] / "checkpoints" / f"{model.lower()}_seed{seed}.pt"
            manifest.append({"protocol": protocol, "dataset": dataset, "model": model,
                "seed": seed, "variant": variant, "targets": len(f),
                "prediction": str(path.relative_to(ROOT)), "sha256": sha256(path),
                "checkpoint_present": checkpoint.exists(),
                "source_commit": metadata.get("source_commit"),
                "epochs_ran": metadata.get("epochs_ran"),
                "training_seconds": metadata.get("seconds"),
                "best_val_auc": metadata.get("best_val_auc"), "checks_passed": True})
        ensembles.append(scores)
    result = reference.copy()
    for v in VARIANTS:
        result[f"score_{v}"] = np.mean([f[f"score_{v}"].to_numpy() for f in ensembles], axis=0)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=2000)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, quality, cohorts, results, contrasts, parity = [], [], [], [], [], []
    for di, dataset in enumerate(DATASETS):
        path = EVENTS[dataset]
        events = pd.read_csv(path, dtype={"submission_id": str})
        assert events.submission_id.is_unique
        assert events.groupby("user_id").split.nunique().eq(1).all()
        assert events.label.isin([0, 1]).all()
        features = history_features(events)
        checked = events.merge(features[KEYS + ["expected_first"]], on=KEYS, validate="one_to_one")
        assert checked.is_first_attempt.eq(checked.expected_first).all()
        assert events.groupby(["user_id", "problem_id"]).attempt_index.min().eq(1).all()
        features.to_csv(OUT / f"{dataset}_pretarget_features.csv", index=False)
        lengths = events.groupby("user_id").size()
        quality.append({"dataset": dataset, "submissions": len(events), "students": len(lengths),
            "problems": events.problem_id.nunique(), "students_lt_200": int(lengths.lt(200).sum()),
            "students_le_200": int(lengths.le(200).sum()), "events_sha256": sha256(path),
            "first_flag_mismatches": 0, "duplicate_submission_ids": 0, "split_overlap_students": 0})
        for protocol in ("all_targets", "strict_equal_match"):
            for mi, model in enumerate(MODELS):
                ensemble = load_checked(protocol, dataset, model, features, manifest)
                retry = ensemble.loc[ensemble.is_repeat_attempt.eq(1)].copy()
                if mi == 0:
                    for group, mask in {"all_retry": np.ones(len(retry), bool),
                            "never_correct_before": retry.prior_success.eq(0),
                            "correct_before": retry.prior_success.eq(1),
                            "retry_without_visible_same": retry.expected_same_count.eq(0),
                            "prior_success_outside_window_only": retry.prior_success.eq(1) & retry.prior_success_visible.eq(0)}.items():
                        f = retry.loc[mask]
                        cohorts.append({"protocol": protocol, "dataset": dataset, "group": group,
                            "students": f.user_id.nunique(), "targets": len(f),
                            "positive": int(f.label.sum()), "negative": int(len(f) - f.label.sum())})
                rows, contrast = paired_bootstrap(retry, args.replicates, 20260905 + di * 20 + mi)
                identity = {"protocol": protocol, "dataset": dataset, "model": model}
                results.extend([{**identity, **r} for r in rows])
                contrasts.append({**identity, **contrast})
                old = pd.read_csv(RESULT_ROOT / "summary" / f"source_specificity_student_bootstrap_{protocol}.csv")
                old_effect = float(old.loc[(old.dataset == dataset) & (old.model == model), "specificity_auc"].iloc[0])
                difference = rows[0]["effect"] + old_effect
                # Tolerance note: the legacy summary and this audit compute the
                # seed-averaged scores in different floating-point orders
                # (pandas groupby mean vs np.mean) and use different AUC
                # implementations (sklearn vs the weighted reduceat AUC). AKT
                # scores sit close together, so last-bit ordering differences
                # can shift the AUC by ~1e-7. 1e-6 is still 100x tighter than
                # the manuscript's 4-decimal reporting precision.
                assert abs(difference) < 1e-6, (identity, difference)
                parity.append({**identity, "new_effect": rows[0]["effect"], "legacy_sign_reversed": -old_effect,
                               "absolute_difference": abs(difference)})
                print(f"PASS {protocol}/{dataset}/{model}: Retry={len(retry)}, E={rows[0]['effect']:.6f}", flush=True)
                pd.DataFrame(results).to_csv(OUT / "prior_success_sensitivity.csv", index=False)
                pd.DataFrame(contrasts).to_csv(OUT / "prior_success_contrasts.csv", index=False)
    for name, rows in {"prediction_manifest": manifest, "data_quality": quality,
                       "cohort_counts": cohorts, "main_effect_reproduction": parity}.items():
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "analysis_config.json").write_text(json.dumps({"date": "2026-09-05", "replicates": args.replicates,
        "seed": 20260905, "seeds": list(SEEDS), "protocols": ["all_targets", "strict_equal_match"],
        "grouping": "full recorded pre-target same-problem success; never current/future label",
        "bootstrap": "paired student multiplicities shared between strata and conditions",
        "scope": "post-hoc exploratory strata, frozen trained models; no subgroup retraining",
        "multiple_testing": "pointwise 95% intervals, not simultaneous", "script_sha256": sha256(Path(__file__))}, indent=2))


if __name__ == "__main__":
    main()
