#!/usr/bin/env python3
"""Create a sanitized attempt-aware table from the official TIKTOC CodeWorkout release."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_DEPS = PROJECT_ROOT / ".deps"
for path in (LOCAL_DEPS, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import pandas as pd
from sklearn.model_selection import train_test_split

from project_paths import PROCESSED_DATA_DIR
from scripts.preprocess.audit_bepkt_attempts import QualityCheck, add_attempt_features, summarize


DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "codeworkout" / "dataset_granular_all.pkl"
DEFAULT_OUTPUT = PROCESSED_DATA_DIR / "codeworkout" / "attempt_aware"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split-seed", type=int, default=0)
    return parser.parse_args()


def codeworkout_ordering_checks(events: pd.DataFrame) -> list[QualityCheck]:
    """Validate that source timestep supplies a deterministic chronological tie-break."""
    source_timestep_missing = int(events["source_timestep"].isna().sum())
    duplicate_source_timesteps = int(
        events.duplicated(["user_id", "source_timestep"]).sum()
    )
    timestep_order = events.sort_values(
        ["user_id", "source_timestep", "submission_id"], kind="stable"
    )
    timestamp_reversals = int(
        timestep_order.groupby("user_id", sort=False)["timestamp"]
        .diff()
        .dt.total_seconds()
        .lt(0)
        .sum()
    )
    tied_rows = events.duplicated(["user_id", "timestamp"], keep=False)
    tied_group_count = int(
        events.loc[tied_rows].groupby(["user_id", "timestamp"]).ngroups
    )
    tie_resolution_valid = (
        source_timestep_missing == 0
        and duplicate_source_timesteps == 0
        and timestamp_reversals == 0
    )
    return [
        QualityCheck(
            "source_timestep_completeness",
            "PASS" if source_timestep_missing == 0 else "FAIL",
            str(source_timestep_missing),
            "0 missing source timesteps",
            "critical",
            "Source timestep is the secondary order for equal server timestamps.",
        ),
        QualityCheck(
            "source_timestep_uniqueness_within_user",
            "PASS" if duplicate_source_timesteps == 0 else "FAIL",
            str(duplicate_source_timesteps),
            "0 duplicate user/timestep keys",
            "critical",
            "A duplicated timestep would leave within-user order ambiguous.",
        ),
        QualityCheck(
            "timestamp_monotonic_in_source_timestep_order",
            "PASS" if timestamp_reversals == 0 else "FAIL",
            str(timestamp_reversals),
            "0 timestamp reversals",
            "critical",
            "Checks source timestep against server chronology independently of output sorting.",
        ),
        QualityCheck(
            "timestamp_tie_resolution",
            "PASS" if tie_resolution_valid else "FAIL",
            f"{int(tied_rows.sum())} rows in {tied_group_count} groups",
            "All timestamp ties have an unambiguous source-timestep order",
            "critical",
            "Equal timestamps are ordered by source timestep, then submission ID.",
        ),
    ]


def compare_legacy_tie_break(events: pd.DataFrame) -> dict[str, int]:
    """Compare source-timestep ordering with the former submission-ID tie-break."""
    official = add_attempt_features(
        events, secondary_order_columns=["source_timestep"]
    )
    legacy = add_attempt_features(events)
    columns = [
        "submission_id",
        "user_event_index",
        "is_first_attempt",
        "is_repeat_attempt",
        "previous_same_label",
    ]
    paired = official[columns].merge(
        legacy[columns],
        on="submission_id",
        suffixes=("_official", "_legacy"),
        validate="one_to_one",
    )

    def changed(column: str) -> int:
        official_values = paired[f"{column}_official"].fillna(-1)
        legacy_values = paired[f"{column}_legacy"].fillna(-1)
        return int(official_values.ne(legacy_values).sum())

    return {
        "changed_user_event_positions": changed("user_event_index"),
        "changed_first_retry_flags": max(
            changed("is_first_attempt"), changed("is_repeat_attempt")
        ),
        "changed_previous_same_labels": changed("previous_same_label"),
    }


def load_source(path: Path) -> tuple[pd.DataFrame, list[QualityCheck]]:
    raw = pd.read_pickle(path)
    required = {"SubjectID", "ProblemID", "CodeStateID", "ServerTimestamp", "Score",
                "binary_correctness", "timestep"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Missing CodeWorkout columns: {sorted(missing)}")

    events = raw[["SubjectID", "ProblemID", "CodeStateID", "ServerTimestamp", "Score",
                  "binary_correctness", "timestep"]].copy()
    events["timestamp"] = pd.to_datetime(events.pop("ServerTimestamp"), errors="coerce")
    events = events.rename(columns={"SubjectID": "source_user_id", "ProblemID": "source_problem_id",
                                    "CodeStateID": "submission_id", "Score": "score_fraction",
                                    "timestep": "source_timestep"})
    user_values = sorted(events["source_user_id"].astype(str).unique())
    problem_values = sorted(events["source_problem_id"].astype(int).unique())
    user_map = {value: index + 1 for index, value in enumerate(user_values)}
    problem_map = {value: index + 1 for index, value in enumerate(problem_values)}
    events["source_user_id"] = events["source_user_id"].astype(str)
    events["user_id"] = events["source_user_id"].map(user_map).astype("int32")
    events["problem_id"] = events["source_problem_id"].astype(int).map(problem_map).astype("int32")
    events["label"] = events["score_fraction"].eq(1.0).astype("int8")
    events["raw_result"] = events["label"].astype("int8")
    events["has_judge_details"] = events["binary_correctness"].map(
        lambda value: isinstance(value, (list, tuple, np.ndarray)) and len(value) > 0
    ).astype("int8")
    events["language"] = "Java"
    events = events.sort_values(
        ["timestamp", "source_timestep", "submission_id"], kind="stable"
    ).reset_index(drop=True)
    events["global_time_index"] = np.arange(len(events), dtype=np.int64)

    all_tests_match = events["binary_correctness"].map(lambda values: int(all(values))).eq(events["label"])
    checks = [
        QualityCheck("submission_id_uniqueness", "PASS" if events["submission_id"].is_unique else "FAIL",
                     str(int(events["submission_id"].duplicated().sum())), "0 duplicates", "critical",
                     "CodeStateID is used as the event key."),
        QualityCheck("timestamp_completeness", "PASS" if events["timestamp"].notna().all() else "FAIL",
                     str(int(events["timestamp"].isna().sum())), "0 missing timestamps", "critical",
                     "Chronological attempt order requires timestamps."),
        QualityCheck("test_case_label_match", "PASS" if all_tests_match.all() else "FAIL",
                     str(int((~all_tests_match).sum())), "all(test-case pass) iff Score == 1", "critical",
                     "Verifies the binary KT label against the granular outcomes."),
        QualityCheck("problem_mapping_contiguous", "PASS" if set(events["problem_id"]) == set(range(1, len(problem_values) + 1)) else "FAIL",
                     f"1..{len(problem_values)}", "contiguous 1-based IDs", "critical",
                     "Required by the explicit-target KT embedding tables."),
    ]
    checks.extend(codeworkout_ordering_checks(events))
    return events, checks


def attach_official_style_split(events: pd.DataFrame, seed: int) -> pd.DataFrame:
    users = np.array(sorted(events["user_id"].unique()))
    train_users, held_out = train_test_split(users, test_size=0.2, random_state=seed)
    val_users, test_users = train_test_split(held_out, test_size=0.5, random_state=seed)
    split_map = {int(user): "train" for user in train_users}
    split_map.update({int(user): "val" for user in val_users})
    split_map.update({int(user): "test" for user in test_users})
    events = events.copy()
    events["split"] = events["user_id"].map(split_map)

    lengths = events.groupby("user_id").size()
    ranks = lengths.rank(method="first", pct=True)
    length_map = pd.cut(ranks, bins=[0, 1 / 3, 2 / 3, 1], labels=["short", "medium", "long"], include_lowest=True)
    events["length_group"] = events["user_id"].map(length_map.astype(str).to_dict())
    return events


def build_summary(events: pd.DataFrame, checks: list[QualityCheck], source: Path, seed: int) -> dict[str, object]:
    pairs = events[["user_id", "problem_id"]].drop_duplicates().shape[0]
    tied_rows = events.duplicated(["user_id", "timestamp"], keep=False)
    tie_break_impact = compare_legacy_tie_break(events)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source.relative_to(PROJECT_ROOT)),
        "source_repository_commit": "8d5b8747a06bb5af3974818b6c2711a7fffddc5a",
        "grain": "one CodeWorkout Java code submission",
        "label_protocol": "label = 1 iff Score == 1.0; verified against all granular test-case outcomes",
        "split_protocol": f"official-style student split 80/10/10 with random_state={seed}",
        "submissions": int(len(events)), "users": int(events["user_id"].nunique()),
        "problems": int(events["problem_id"].nunique()), "student_problem_pairs": int(pairs),
        "first_attempts": int(events["is_first_attempt"].sum()),
        "repeat_attempts": int(events["is_repeat_attempt"].sum()),
        "repeat_share": float(events["is_repeat_attempt"].mean()),
        "consecutive_retries": int(events["is_consecutive_retry"].sum()),
        "consecutive_retry_share": float(events["is_consecutive_retry"].mean()),
        "revisits": int(events["is_revisit"].sum()), "revisit_share": float(events["is_revisit"].mean()),
        "mean_attempts_per_student_problem": len(events) / pairs,
        "correct_rate": float(events["label"].mean()),
        "first_correct_rate": float(events.loc[events["is_first_attempt"].eq(1), "label"].mean()),
        "repeat_correct_rate": float(events.loc[events["is_repeat_attempt"].eq(1), "label"].mean()),
        "min_timestamp": events["timestamp"].min().isoformat(),
        "max_timestamp": events["timestamp"].max().isoformat(),
        "tied_user_timestamp_rows": int(tied_rows.sum()),
        "tied_user_timestamp_groups": int(
            events.loc[tied_rows].groupby(["user_id", "timestamp"]).ngroups
        ),
        "equal_timestamp_order": "source_timestep, then submission_id",
        "legacy_tie_break_impact": tie_break_impact,
        "quality_check_status_counts": pd.Series([check.status for check in checks]).value_counts().to_dict(),
    }


def write_report(path: Path, summary: dict[str, object], checks: list[QualityCheck]) -> None:
    checks_frame = pd.DataFrame(asdict(check) for check in checks).astype(str)
    headers = list(checks_frame.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in checks_frame.to_numpy().tolist())
    text = f"""# CodeWorkout/TIKTOC 提交粒度审计

## 结论

官方 TIKTOC `all submissions` 文件可用于外部 attempt-aware 复现。数据包含
{summary['submissions']:,} 条提交、{summary['users']} 名学生、{summary['problems']} 道题；
重复提交占 {100 * summary['repeat_share']:.2f}%，高于 BePKT 的 68.52%。

首次提交正确率为 {100 * summary['first_correct_rate']:.2f}%，重复提交正确率为
{100 * summary['repeat_correct_rate']:.2f}%。这只是描述性差异，不能替代模型比较。

## 关键处理

- 按 `ServerTimestamp` 在学生内重新排序；同秒提交按 `source_timestep` 排序，最后以 `submission_id` 破同分。作者 pickle 的物理行序不是时间顺序。
- 正确标签定义为 `Score == 1.0`，并逐行验证等价于所有测试用例通过。
- 使用作者代码一致的学生级 80/10/10 切分与 `random_state=0`。
- 输出表不包含学生代码、AST 或 embedding，只保留评测需要的匿名事件字段。

## 数据质量检查

{chr(10).join(lines)}

## 限制

- 该增强版只覆盖 17 道具有完整测试用例的题目，外部有效性仍有限。
- pickle 来自论文作者仓库，读取依赖 `javalang==0.13.0`。
- 学生标识已经匿名化；本项目再次映射为连续整数 ID。
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    events, checks = load_source(args.input)
    events = add_attempt_features(
        events, secondary_order_columns=["source_timestep"]
    )
    events = attach_official_style_split(events, args.split_seed)
    tie_break_impact = compare_legacy_tie_break(events)
    unclassified = int(events["attempt_type"].eq("unclassified").sum())
    negative_gaps = int(events["seconds_since_previous_submission"].dropna().lt(0).sum())
    split_overlap = sum(len(set(events.loc[events["split"].eq(a), "user_id"]) &
                            set(events.loc[events["split"].eq(b), "user_id"]))
                        for a, b in (("train", "val"), ("train", "test"), ("val", "test")))
    checks.extend([
        QualityCheck(
            "first_retry_invariance_to_timestamp_tie_break",
            "PASS" if tie_break_impact["changed_first_retry_flags"] == 0 else "WARN",
            str(tie_break_impact["changed_first_retry_flags"]),
            "0 First/Retry flag changes",
            "critical",
            "Quantifies whether the former submission-ID tie-break changed target type.",
        ),
        QualityCheck("attempt_type_partition", "PASS" if unclassified == 0 else "FAIL", str(unclassified),
                     "0 unclassified", "critical", "First, consecutive retry, and revisit are exhaustive."),
        QualityCheck("within_user_temporal_order", "PASS" if negative_gaps == 0 else "FAIL", str(negative_gaps),
                     "0 negative gaps", "critical", "Prevents future-to-past sequence leakage."),
        QualityCheck("student_split_disjoint", "PASS" if split_overlap == 0 else "FAIL", str(split_overlap),
                     "0 overlapping users", "critical", "Prevents student leakage across splits."),
    ])
    summary = build_summary(events, checks, args.input, args.split_seed)
    output_columns = [
        "submission_id", "global_time_index", "user_id", "source_user_id", "problem_id",
        "source_problem_id", "timestamp", "score_fraction", "raw_result", "label",
        "has_judge_details", "language", "source_timestep", "user_event_index",
        "user_sequence_length", "attempt_index", "attempt_bucket", "attempt_type",
        "is_first_attempt", "is_repeat_attempt", "is_consecutive_retry", "is_revisit",
        "has_prior_user_history", "is_max1000_target", "previous_problem_id", "previous_label",
        "previous_same_label", "previous_same_raw_result", "seconds_since_previous_submission",
        "seconds_since_previous_same_problem", "length_group", "split",
    ]
    events[output_columns].to_csv(args.output_dir / "attempt_aware_submissions.csv", index=False)
    pd.DataFrame(asdict(check) for check in checks).to_csv(args.output_dir / "quality_checks.csv", index=False)
    for name, table in summarize(events).items():
        table.to_csv(args.output_dir / f"{name}.csv", index=False)
    (args.output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(args.output_dir / "AUDIT_REPORT.md", summary, checks)
    failed = [check.check for check in checks if check.status == "FAIL"]
    if failed:
        raise RuntimeError("Failed data checks: " + ", ".join(failed))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
