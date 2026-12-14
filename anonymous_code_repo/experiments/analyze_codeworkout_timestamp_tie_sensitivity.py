#!/usr/bin/env python3
"""Recompute CodeWorkout metrics after excluding timestamp-tie-sensitive targets.

This is a fixed-prediction sensitivity analysis.  It deliberately reads the
completed aggregate prediction files, so it does not train or modify a model.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.analyze_overall_mixture import merge_seed_scores, weighted_auc_for_mix
from experiments.summarize_source_model_specificity import (
    metric_values,
    student_bootstrap_auc,
)
from scripts.preprocess.audit_bepkt_attempts import add_attempt_features


RESULT_ROOT = (
    ROOT / "results" / "current" / "source_intervention_retraining" / "context_200"
)
DEFAULT_DATA = (
    ROOT
    / "data"
    / "processed"
    / "codeworkout"
    / "attempt_aware"
    / "attempt_aware_submissions.csv"
)
DEFAULT_OUTPUT = RESULT_ROOT / "timestamp_tie_sensitivity_2026-09-08"
MODELS = ("DKT", "SAKT", "AKT", "SimpleKT")
SEEDS = (42, 123, 456)
PROTOCOLS = ("all_targets", "strict_equal_match")
RETRY_SHARES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
TARGET_KEYS = (
    "submission_id",
    "user_id",
    "label",
    "is_first_attempt",
    "is_repeat_attempt",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=8092026)
    return parser.parse_args()


def find_changed_previous_same_targets(events: pd.DataFrame) -> pd.DataFrame:
    """Return rows whose previous-same label depends on the timestamp tie-break."""

    official = add_attempt_features(
        events, secondary_order_columns=["source_timestep"]
    )
    legacy = add_attempt_features(events)
    metadata = [
        "submission_id",
        "user_id",
        "problem_id",
        "timestamp",
        "source_timestep",
        "split",
        "label",
        "is_first_attempt",
        "is_repeat_attempt",
        "user_event_index",
        "previous_same_label",
    ]
    paired = official[metadata].merge(
        legacy[
            [
                "submission_id",
                "user_event_index",
                "is_first_attempt",
                "is_repeat_attempt",
                "previous_same_label",
            ]
        ],
        on="submission_id",
        suffixes=("_source_timestep", "_submission_id"),
        validate="one_to_one",
    )
    changed = paired[
        paired["previous_same_label_source_timestep"]
        .fillna(-1)
        .ne(paired["previous_same_label_submission_id"].fillna(-1))
    ].copy()
    changed["exclude_from_evaluation"] = changed["split"].eq("test")
    return changed.sort_values(
        ["split", "user_id", "source_timestep", "submission_id"], kind="stable"
    ).reset_index(drop=True)


def exclude_affected_targets(
    predictions: pd.DataFrame, submission_ids: set[str]
) -> pd.DataFrame:
    ids = predictions["submission_id"].astype(str)
    return predictions.loc[~ids.isin(submission_ids)].copy()


def aggregate_prediction_path(protocol: str, seed: int, variant: str) -> Path:
    base = RESULT_ROOT / protocol / "codeworkout" / f"seed_{seed}"
    if variant == "control":
        base = base / "target_query_control"
    elif variant == "matched":
        base = base / "matched_different_response_control"
    elif variant != "same":
        raise ValueError(f"Unknown variant: {variant}")
    return base / "retrained_predictions.csv"


def load_frozen_ensemble(protocol: str, model: str, variant: str) -> pd.DataFrame:
    """Load one model from aggregate files and average its three seed scores."""

    frames = []
    for seed in SEEDS:
        path = aggregate_prediction_path(protocol, seed, variant)
        if not path.exists():
            raise FileNotFoundError(path)
        aggregate = pd.read_csv(path, dtype={"submission_id": str})
        frame = aggregate.loc[aggregate["model"].eq(model)].copy()
        if len(frame) == 0:
            raise ValueError(f"No {model} rows in {path}")
        if frame["submission_id"].duplicated().any():
            raise ValueError(f"Duplicate targets for {model} in {path}")
        frames.append(frame)
    return merge_seed_scores(frames, SEEDS)


def pair_specificity_scores(protocol: str, model: str) -> pd.DataFrame:
    same = load_frozen_ensemble(protocol, model, "same")
    matched = load_frozen_ensemble(protocol, model, "matched")
    paired = same.rename(columns={"score": "score_same"}).merge(
        matched[list(TARGET_KEYS) + ["score"]].rename(
            columns={"score": "score_matched"}
        ),
        on=list(TARGET_KEYS),
        how="inner",
        validate="one_to_one",
    )
    if len(paired) != len(same):
        raise ValueError(f"Variant target mismatch: {protocol}/{model}")
    return paired


def specificity_auc(frame: pd.DataFrame) -> float:
    same = metric_values(frame, "score_same")["auc"]
    matched = metric_values(frame, "score_matched")["auc"]
    return float(same - matched)


def control_auc_rows(excluded_ids: set[str]) -> list[dict[str, object]]:
    rows = []
    for model in MODELS:
        original = load_frozen_ensemble("all_targets", model, "control")
        filtered = exclude_affected_targets(original, excluded_ids)
        for target_type, column in (
            ("First", "is_first_attempt"),
            ("Retry", "is_repeat_attempt"),
            ("Overall", None),
        ):
            before = original if column is None else original[original[column].eq(1)]
            after = filtered if column is None else filtered[filtered[column].eq(1)]
            auc_before = float(roc_auc_score(before["label"], before["score"]))
            auc_after = float(roc_auc_score(after["label"], after["score"]))
            rows.append(
                {
                    "model": model,
                    "target_type": target_type,
                    "targets_before": len(before),
                    "targets_after": len(after),
                    "excluded_targets": len(before) - len(after),
                    "auc_before": auc_before,
                    "auc_after": auc_after,
                    "auc_change": auc_after - auc_before,
                }
            )
    return rows


def mixture_rows(excluded_ids: set[str]) -> list[dict[str, object]]:
    rows = []
    for model in MODELS:
        original = load_frozen_ensemble("all_targets", model, "control")
        filtered = exclude_affected_targets(original, excluded_ids)
        for retry_share in RETRY_SHARES:
            auc_before = weighted_auc_for_mix(original, "score", retry_share)
            auc_after = weighted_auc_for_mix(filtered, "score", retry_share)
            rows.append(
                {
                    "model": model,
                    "retry_share": retry_share,
                    "auc_before": auc_before,
                    "auc_after": auc_after,
                    "auc_change": auc_after - auc_before,
                }
            )
    return rows


def specificity_rows(
    excluded_ids: set[str], replicates: int, bootstrap_seed: int
) -> list[dict[str, object]]:
    rows = []
    counter = 0
    for protocol in PROTOCOLS:
        for model in MODELS:
            original = pair_specificity_scores(protocol, model)
            original = original[original["is_repeat_attempt"].eq(1)].copy()
            filtered = exclude_affected_targets(original, excluded_ids)
            before = specificity_auc(original)
            after = specificity_auc(filtered)
            before_low, before_high, before_valid = student_bootstrap_auc(
                original, replicates, bootstrap_seed + counter
            )
            after_low, after_high, after_valid = student_bootstrap_auc(
                filtered, replicates, bootstrap_seed + counter
            )
            rows.append(
                {
                    "protocol": protocol,
                    "model": model,
                    "retry_targets_before": len(original),
                    "retry_targets_after": len(filtered),
                    "excluded_targets": len(original) - len(filtered),
                    "specificity_auc_before": before,
                    "specificity_auc_after": after,
                    "specificity_auc_change": after - before,
                    "same_history_contribution_auc_before": -before,
                    "same_history_contribution_auc_after": -after,
                    "same_history_contribution_auc_change": -(after - before),
                    "ci_low_before": before_low,
                    "ci_high_before": before_high,
                    "ci_low_after": after_low,
                    "ci_high_after": after_high,
                    "contribution_ci_low_before": -before_high,
                    "contribution_ci_high_before": -before_low,
                    "contribution_ci_low_after": -after_high,
                    "contribution_ci_high_after": -after_low,
                    "bootstrap_replicates_before": before_valid,
                    "bootstrap_replicates_after": after_valid,
                }
            )
            counter += 1
    return rows


def write_report(
    path: Path,
    affected: pd.DataFrame,
    control: pd.DataFrame,
    specificity: pd.DataFrame,
    mixture: pd.DataFrame,
) -> None:
    test_affected = int(affected["exclude_from_evaluation"].sum())
    max_control_change = float(control["auc_change"].abs().max())
    max_specificity_change = float(
        specificity["same_history_contribution_auc_change"].abs().max()
    )
    max_mixture_change = float(mixture["auc_change"].abs().max())
    control_ranks_unchanged = all(
        group.sort_values("auc_before", ascending=False)["model"].tolist()
        == group.sort_values("auc_after", ascending=False)["model"].tolist()
        for _, group in control.groupby("target_type")
    )
    contribution_ranks_unchanged = all(
        group.sort_values(
            "same_history_contribution_auc_before", ascending=False
        )["model"].tolist()
        == group.sort_values(
            "same_history_contribution_auc_after", ascending=False
        )["model"].tolist()
        for _, group in specificity.groupby("protocol")
    )
    ci_judgments_unchanged = bool(
        (
            specificity["contribution_ci_low_before"].gt(0)
            == specificity["contribution_ci_low_after"].gt(0)
        ).all()
    )
    text = f"""# CodeWorkout 同秒顺序敏感性检查

## 直接结论

CodeWorkout 共发现 {len(affected)} 条记录的 `previous_same_label` 会随同秒排序规则变化，
其中 {test_affected} 条属于测试集。本检查没有重新训练模型，只从已完成的固定预测中排除
这 {test_affected} 个测试目标并重新计算指标。

- First/Retry/Overall AUC 的最大绝对变化：{max_control_change:.6f}
  （{100 * max_control_change:.3f} 个 AUC 百分点）
- Retry 同题额外贡献的最大绝对变化：{max_specificity_change:.6f}
  （{100 * max_specificity_change:.3f} 个 AUC 百分点）
- 连续构成扫描 AUC 的最大绝对变化：{max_mixture_change:.6f}
  （{100 * max_mixture_change:.3f} 个 AUC 百分点）
- First/Retry/Overall 模型排序是否保持不变：{'是' if control_ranks_unchanged else '否'}
- 同题额外贡献的模型排序是否保持不变：{'是' if contribution_ranks_unchanged else '否'}
- 同题额外贡献 CI 是否跨 0 的判断是否保持不变：{'是' if ci_judgments_unchanged else '否'}

该结果是固定预测敏感性检查，只回答“去掉顺序不明确的评价目标后，报告值是否变化”。
它不等同于在修正后的训练序列上重新训练模型。

## 输出

- `affected_targets.csv`：全部 4 条受影响记录及其数据切分。
- `control_auc_sensitivity.csv`：分组 AUC 排除前后对照。
- `specificity_auc_sensitivity.csv`：两套协议的 Retry 同题额外依赖及学生级区间。
- `overall_mixture_sensitivity.csv`：不同 Retry 权重下的 Overall AUC 对照。
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(
        args.data, dtype={"submission_id": str}, parse_dates=["timestamp"]
    )
    affected = find_changed_previous_same_targets(events)
    excluded_ids = set(
        affected.loc[affected["exclude_from_evaluation"], "submission_id"].astype(str)
    )
    if len(affected) != 4 or len(excluded_ids) != 2:
        raise ValueError(
            f"Expected 4 affected rows and 2 test targets, got "
            f"{len(affected)} and {len(excluded_ids)}"
        )

    control = pd.DataFrame(control_auc_rows(excluded_ids))
    mixture = pd.DataFrame(mixture_rows(excluded_ids))
    specificity = pd.DataFrame(
        specificity_rows(
            excluded_ids, args.bootstrap_replicates, args.bootstrap_seed
        )
    )

    affected.to_csv(args.output_dir / "affected_targets.csv", index=False)
    control.to_csv(args.output_dir / "control_auc_sensitivity.csv", index=False)
    specificity.to_csv(
        args.output_dir / "specificity_auc_sensitivity.csv", index=False
    )
    mixture.to_csv(args.output_dir / "overall_mixture_sensitivity.csv", index=False)
    write_report(
        args.output_dir / "README.md", affected, control, specificity, mixture
    )
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_type": "fixed-prediction exclusion sensitivity analysis",
        "training_performed": False,
        "prediction_source": "completed aggregate retrained_predictions.csv files",
        "affected_rows_all_splits": len(affected),
        "excluded_test_targets": len(excluded_ids),
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.bootstrap_seed,
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print((args.output_dir / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
