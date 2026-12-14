#!/usr/bin/env python3
"""Build an attempt-aware BePKT event table and data-quality audit artifacts.

The script preserves the binary label used by BePKT's published PDKT export
(`raw result == 0` is correct; every other raw status is incorrect), while also
retaining the raw judge status and whether detailed judge information exists.
This makes it possible to run sensitivity analyses without silently changing
the original benchmark protocol.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT_HINT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT_HINT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_HINT))

from project_paths import PROCESSED_DATA_DIR, PROJECT_ROOT, raw_path, split_path


RAW_COLUMNS = [
    "id",
    "problem_id",
    "create_time",
    "user_id",
    "result",
    "info",
    "language",
]
ATTEMPT_TYPES = ["first_for_student_problem", "consecutive_retry", "revisit"]


@dataclass(frozen=True)
class QualityCheck:
    check: str
    status: str
    value: str
    expectation: str
    severity: str
    note: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-submissions",
        type=Path,
        default=raw_path("bepkt", "raw_data", "submission.csv"),
    )
    parser.add_argument(
        "--pdkt-sequence",
        type=Path,
        default=raw_path("bepkt", "used_in_pdkt", "user_sequence.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DATA_DIR / "bepkt" / "attempt_aware",
    )
    return parser.parse_args()


def _is_empty_judge_info(series: pd.Series) -> pd.Series:
    normalized = series.fillna("").astype(str).str.strip().str.lower()
    return normalized.isin({"", "{}", "null", "none"})


def load_student_split_assignments() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return one split assignment per user and row counts from split files."""
    assignments: list[pd.DataFrame] = []
    counts: list[pd.DataFrame] = []
    for length_group in ("short", "medium", "long"):
        for split in ("train", "val", "test"):
            path = split_path("", length_group, split)
            frame = pd.read_csv(path, usecols=["user_id"])
            assignments.append(
                frame[["user_id"]]
                .drop_duplicates()
                .assign(length_group=length_group, split=split, split_source=str(path))
            )
            counts.append(
                frame.groupby("user_id", as_index=False)
                .size()
                .rename(columns={"size": "split_row_count"})
                .assign(length_group=length_group, split=split)
            )

    assignment_df = pd.concat(assignments, ignore_index=True)
    count_df = pd.concat(counts, ignore_index=True)
    return assignment_df, count_df


def load_and_validate_sources(
    raw_submissions: Path, pdkt_sequence: Path
) -> tuple[pd.DataFrame, list[QualityCheck]]:
    raw = pd.read_csv(raw_submissions, usecols=RAW_COLUMNS)
    raw["timestamp"] = pd.to_datetime(raw.pop("create_time"), utc=True, errors="coerce")
    raw = raw.rename(columns={"id": "submission_id", "result": "raw_result"})
    raw["raw_result"] = pd.to_numeric(raw["raw_result"], errors="coerce").astype("Int64")
    raw["label"] = (raw["raw_result"] == 0).astype("int8")
    raw["has_judge_details"] = (~_is_empty_judge_info(raw["info"])).astype("int8")

    chronological = raw.sort_values(
        ["timestamp", "submission_id"], kind="stable", na_position="last"
    ).reset_index(drop=True)
    chronological["global_time_index"] = np.arange(len(chronological), dtype=np.int64)

    pdkt = pd.read_csv(
        pdkt_sequence,
        usecols=["user_id", "problem_id", "result", "language"],
    )
    checks: list[QualityCheck] = []

    checks.append(
        QualityCheck(
            "submission_id_uniqueness",
            "PASS" if chronological["submission_id"].is_unique else "FAIL",
            str(int(chronological["submission_id"].duplicated().sum())),
            "0 duplicated submission IDs",
            "critical",
            "Submission ID is the event-level candidate key.",
        )
    )
    missing_timestamps = int(chronological["timestamp"].isna().sum())
    checks.append(
        QualityCheck(
            "timestamp_completeness",
            "PASS" if missing_timestamps == 0 else "FAIL",
            str(missing_timestamps),
            "0 missing or unparseable timestamps",
            "critical",
            "Attempt order is undefined when timestamps are missing.",
        )
    )
    duplicate_event_keys = int(
        chronological.duplicated(["user_id", "problem_id", "timestamp"]).sum()
    )
    checks.append(
        QualityCheck(
            "user_problem_timestamp_uniqueness",
            "PASS" if duplicate_event_keys == 0 else "WARN",
            str(duplicate_event_keys),
            "0 duplicated user/problem/timestamp keys",
            "medium",
            "Tied events require a documented secondary ordering rule.",
        )
    )

    same_rows = len(chronological) == len(pdkt)
    checks.append(
        QualityCheck(
            "pdkt_row_count_match",
            "PASS" if same_rows else "FAIL",
            f"raw={len(chronological)}, pdkt={len(pdkt)}",
            "Equal row counts",
            "critical",
            "The published PDKT export should cover every raw submission.",
        )
    )

    keys_match = False
    labels_match = False
    if same_rows:
        language_raw = chronological["language"].fillna("").astype(str).to_numpy()
        language_pdkt = pdkt["language"].fillna("").astype(str).to_numpy()
        keys_match = bool(
            np.array_equal(chronological["user_id"].to_numpy(), pdkt["user_id"].to_numpy())
            and np.array_equal(
                chronological["problem_id"].to_numpy(), pdkt["problem_id"].to_numpy()
            )
            and np.array_equal(language_raw, language_pdkt)
        )
        labels_match = bool(
            np.array_equal(chronological["label"].to_numpy(), pdkt["result"].to_numpy())
        )
    checks.append(
        QualityCheck(
            "pdkt_chronological_key_match",
            "PASS" if keys_match else "FAIL",
            str(keys_match),
            "Raw events sorted by timestamp match PDKT user/problem/language order",
            "critical",
            "Confirms the sequence construction used by the published export.",
        )
    )
    checks.append(
        QualityCheck(
            "pdkt_binary_label_match",
            "PASS" if labels_match else "FAIL",
            str(labels_match),
            "PDKT result equals (raw result == 0)",
            "critical",
            "Confirms the benchmark's binary response mapping.",
        )
    )

    return chronological, checks


def add_attempt_features(
    chronological: pd.DataFrame,
    secondary_order_columns: Iterable[str] = (),
) -> pd.DataFrame:
    secondary_order_columns = list(secondary_order_columns)
    missing_order_columns = set(secondary_order_columns) - set(chronological.columns)
    if missing_order_columns:
        raise ValueError(
            f"Missing secondary order columns: {sorted(missing_order_columns)}"
        )
    events = chronological.sort_values(
        ["user_id", "timestamp", *secondary_order_columns, "submission_id"],
        kind="stable",
    ).reset_index(drop=True)

    user_group = events.groupby("user_id", sort=False)
    pair_group = events.groupby(["user_id", "problem_id"], sort=False)

    events["user_event_index"] = user_group.cumcount().add(1).astype("int32")
    events["user_sequence_length"] = user_group["submission_id"].transform("size").astype("int32")
    events["attempt_index"] = pair_group.cumcount().add(1).astype("int32")
    events["previous_problem_id"] = user_group["problem_id"].shift().astype("Int64")
    events["previous_label"] = user_group["label"].shift().astype("Int8")
    events["previous_same_label"] = pair_group["label"].shift().astype("Int8")
    events["previous_same_raw_result"] = pair_group["raw_result"].shift().astype("Int64")

    events["seconds_since_previous_submission"] = (
        events["timestamp"] - user_group["timestamp"].shift()
    ).dt.total_seconds()
    events["seconds_since_previous_same_problem"] = (
        events["timestamp"] - pair_group["timestamp"].shift()
    ).dt.total_seconds()

    events["is_first_attempt"] = (events["attempt_index"] == 1).astype("int8")
    events["is_repeat_attempt"] = (events["attempt_index"] > 1).astype("int8")
    events["is_consecutive_retry"] = (
        (events["attempt_index"] > 1)
        & (events["previous_problem_id"] == events["problem_id"])
    ).astype("int8")
    events["is_revisit"] = (
        (events["attempt_index"] > 1)
        & (events["previous_problem_id"] != events["problem_id"])
    ).astype("int8")
    events["has_prior_user_history"] = (events["user_event_index"] > 1).astype("int8")
    events["is_max1000_target"] = (
        (events["user_event_index"] > 1)
        & (events["user_event_index"] > events["user_sequence_length"] - 1000)
    ).astype("int8")

    events["attempt_type"] = np.select(
        [
            events["is_first_attempt"].eq(1),
            events["is_consecutive_retry"].eq(1),
            events["is_revisit"].eq(1),
        ],
        ATTEMPT_TYPES,
        default="unclassified",
    )
    events["attempt_bucket"] = events["attempt_index"].astype(str)
    events.loc[events["attempt_index"] >= 6, "attempt_bucket"] = "6+"
    events["attempt_bucket"] = pd.Categorical(
        events["attempt_bucket"], categories=["1", "2", "3", "4", "5", "6+"], ordered=True
    )
    return events


def attach_existing_splits(
    events: pd.DataFrame, checks: list[QualityCheck]
) -> tuple[pd.DataFrame, list[QualityCheck]]:
    assignments, split_counts = load_student_split_assignments()
    duplicate_assignments = int(assignments["user_id"].duplicated().sum())
    checks.append(
        QualityCheck(
            "student_split_uniqueness",
            "PASS" if duplicate_assignments == 0 else "FAIL",
            str(duplicate_assignments),
            "Each user belongs to exactly one length-group/split cell",
            "critical",
            "Prevents student leakage across train, validation, and test.",
        )
    )

    assignment_unique = assignments.drop_duplicates("user_id", keep=False)
    merged = events.merge(
        assignment_unique[["user_id", "length_group", "split"]],
        on="user_id",
        how="left",
        validate="many_to_one",
    )
    missing_users = int(merged.loc[merged["split"].isna(), "user_id"].nunique())
    checks.append(
        QualityCheck(
            "student_split_coverage",
            "PASS" if missing_users == 0 else "FAIL",
            str(missing_users),
            "Every raw-data user has a split assignment",
            "critical",
            "Missing users would make subgroup evaluation incomparable to existing models.",
        )
    )

    raw_counts = events.groupby("user_id", as_index=False).size().rename(columns={"size": "raw_row_count"})
    count_compare = raw_counts.merge(
        split_counts[["user_id", "split_row_count"]], on="user_id", how="outer"
    ).fillna(-1)
    mismatched_counts = int((count_compare["raw_row_count"] != count_compare["split_row_count"]).sum())
    checks.append(
        QualityCheck(
            "split_row_coverage",
            "PASS" if mismatched_counts == 0 else "FAIL",
            str(mismatched_counts),
            "Raw and existing processed row counts match for every user",
            "high",
            "Detects dropped, duplicated, or reassigned submissions in the current pipeline.",
        )
    )
    return merged, checks


def summarize(events: pd.DataFrame) -> dict[str, pd.DataFrame]:
    events = events.copy()
    events["student_problem_key"] = (
        events["user_id"].astype(str) + "::" + events["problem_id"].astype(str)
    )
    result_status = (
        events.groupby("raw_result", dropna=False)
        .agg(
            submissions=("submission_id", "size"),
            users=("user_id", "nunique"),
            problems=("problem_id", "nunique"),
            judge_details=("has_judge_details", "sum"),
            first_attempts=("is_first_attempt", "sum"),
            repeat_attempts=("is_repeat_attempt", "sum"),
        )
        .reset_index()
    )
    result_status["submission_share"] = result_status["submissions"] / len(events)
    result_status["judge_details_rate"] = (
        result_status["judge_details"] / result_status["submissions"]
    )

    attempt_type = (
        events.groupby("attempt_type", observed=True)
        .agg(
            submissions=("submission_id", "size"),
            users=("user_id", "nunique"),
            student_problem_pairs=("student_problem_key", "nunique"),
            correct=("label", "sum"),
            with_judge_details=("has_judge_details", "sum"),
        )
        .reset_index()
    )
    attempt_type["submission_share"] = attempt_type["submissions"] / len(events)
    attempt_type["correct_rate"] = attempt_type["correct"] / attempt_type["submissions"]
    attempt_type["judge_details_rate"] = (
        attempt_type["with_judge_details"] / attempt_type["submissions"]
    )

    attempt_bucket = (
        events.groupby("attempt_bucket", observed=False)
        .agg(
            submissions=("submission_id", "size"),
            users=("user_id", "nunique"),
            correct=("label", "sum"),
        )
        .reset_index()
    )
    attempt_bucket["submission_share"] = attempt_bucket["submissions"] / len(events)
    attempt_bucket["correct_rate"] = attempt_bucket["correct"] / attempt_bucket["submissions"]

    split_summary = (
        events.groupby(["length_group", "split"], dropna=False)
        .agg(
            submissions=("submission_id", "size"),
            users=("user_id", "nunique"),
            problems=("problem_id", "nunique"),
            repeat_attempts=("is_repeat_attempt", "sum"),
            correct=("label", "sum"),
        )
        .reset_index()
    )
    split_summary["repeat_share"] = split_summary["repeat_attempts"] / split_summary["submissions"]
    split_summary["correct_rate"] = split_summary["correct"] / split_summary["submissions"]

    return {
        "result_status_summary": result_status,
        "attempt_type_summary": attempt_type,
        "attempt_bucket_summary": attempt_bucket,
        "split_summary": split_summary,
    }


def dataset_summary(events: pd.DataFrame, checks: Iterable[QualityCheck]) -> dict[str, object]:
    pairs = events[["user_id", "problem_id"]].drop_duplicates().shape[0]
    repeat_attempts = int(events["is_repeat_attempt"].sum())
    consecutive = int(events["is_consecutive_retry"].sum())
    revisits = int(events["is_revisit"].sum())
    judge_detail_rows = int(events["has_judge_details"].sum())
    status_counts = events["raw_result"].value_counts(dropna=False).sort_index()
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "grain": "one online-judge submission",
        "label_protocol": "label = 1 iff raw_result == 0; matches used_in_pdkt/user_sequence.csv",
        "submissions": int(len(events)),
        "users": int(events["user_id"].nunique()),
        "problems": int(events["problem_id"].nunique()),
        "student_problem_pairs": int(pairs),
        "first_attempts": int(len(events) - repeat_attempts),
        "repeat_attempts": repeat_attempts,
        "repeat_share": repeat_attempts / len(events),
        "consecutive_retries": consecutive,
        "consecutive_retry_share": consecutive / len(events),
        "revisits": revisits,
        "revisit_share": revisits / len(events),
        "mean_attempts_per_student_problem": len(events) / pairs,
        "correct_rate": float(events["label"].mean()),
        "judge_detail_rows": judge_detail_rows,
        "judge_detail_rate": judge_detail_rows / len(events),
        "min_timestamp": events["timestamp"].min().isoformat(),
        "max_timestamp": events["timestamp"].max().isoformat(),
        "raw_result_counts": {str(key): int(value) for key, value in status_counts.items()},
        "quality_check_status_counts": pd.Series([check.status for check in checks]).value_counts().to_dict(),
    }


def write_markdown_report(
    output_path: Path,
    summary: dict[str, object],
    tables: dict[str, pd.DataFrame],
    checks: list[QualityCheck],
) -> None:
    def pct(value: float) -> str:
        return f"{100 * value:.2f}%"

    def to_markdown(frame: pd.DataFrame) -> str:
        """Render a compact Markdown table without optional dependencies."""
        display = frame.fillna("").astype(str)
        headers = [str(column).replace("|", "\\|") for column in display.columns]
        rows = [
            [value.replace("|", "\\|").replace("\n", " ") for value in row]
            for row in display.to_numpy().tolist()
        ]
        lines = ["| " + " | ".join(headers) + " |"]
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        return "\n".join(lines)

    check_table = pd.DataFrame(asdict(check) for check in checks)
    attempt_type = tables["attempt_type_summary"].copy()
    attempt_type["submission_share"] = attempt_type["submission_share"].map(pct)
    attempt_type["correct_rate"] = attempt_type["correct_rate"].map(pct)
    attempt_type["judge_details_rate"] = attempt_type["judge_details_rate"].map(pct)
    attempt_bucket = tables["attempt_bucket_summary"].copy()
    attempt_bucket["submission_share"] = attempt_bucket["submission_share"].map(pct)
    attempt_bucket["correct_rate"] = attempt_bucket["correct_rate"].map(pct)
    status = tables["result_status_summary"].copy()
    status["submission_share"] = status["submission_share"].map(pct)
    status["judge_details_rate"] = status["judge_details_rate"].map(pct)

    report = f"""# BePKT 提交粒度数据质量审计

## 结论

BePKT 包含 {summary['submissions']:,} 条提交、{summary['users']:,} 名学生、
{summary['problems']:,} 道题和 {summary['student_problem_pairs']:,} 个学生—题目对。
重复提交占 {pct(float(summary['repeat_share']))}，其中连续重试占
{pct(float(summary['consecutive_retry_share']))}，隔题后重做占
{pct(float(summary['revisit_share']))}。数据量足以支持 attempt-aware 评测。

当前二元标签严格复现 BePKT 的 PDKT 导出：仅原始 `result == 0` 记为正确。
但只有 {pct(float(summary['judge_detail_rate']))} 的提交带详细判题信息，
因此原始状态语义敏感性分析应作为后续实验的一部分。

## 数据集与粒度

- 分析粒度：每行一条在线判题提交。
- 时间范围：{summary['min_timestamp']} 至 {summary['max_timestamp']}。
- 平均每个学生—题目对提交 {float(summary['mean_attempts_per_student_problem']):.3f} 次。
- 总体正确率：{pct(float(summary['correct_rate']))}。
- 学生级 train/validation/test assignment 沿用当前项目已有切分。

## 数据质量检查

{to_markdown(check_table)}

## 提交类型分布

{to_markdown(attempt_type)}

## 按尝试次数分布

{to_markdown(attempt_bucket)}

## 原始判题状态

{to_markdown(status)}

## 主要风险与处理

1. `result == 0` 的正确映射已由发布版 PDKT 序列逐行验证。
2. `-2`、`6`、`7` 等状态没有详细 judge payload；在确认平台枚举前，
   不把它们擅自删除，而是保留 `has_judge_details` 供敏感性分析。
3. 连续重试与隔题后重做具有不同含义，后续模型结果必须分别报告。
4. 每个学生的第一条事件没有历史，不能作为标准 next-response KT 目标；
   使用 `has_prior_user_history` 排除即可。

## 后续自动化门槛

- submission ID 唯一、时间戳完整、PDKT 标签映射一致应始终为 PASS。
- 每名学生必须只出现在一个 train/validation/test split 中。
- 原始数据与 processed split 的逐学生行数必须一致。
- 新增预测文件必须可按 `submission_id` 一对一回连到本表。
"""
    output_path.write_text(report, encoding="utf-8")


def run(raw_submissions: Path, pdkt_sequence: Path, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    chronological, checks = load_and_validate_sources(raw_submissions, pdkt_sequence)
    events = add_attempt_features(chronological)
    events, checks = attach_existing_splits(events, checks)

    unclassified = int((events["attempt_type"] == "unclassified").sum())
    checks.append(
        QualityCheck(
            "attempt_type_partition",
            "PASS" if unclassified == 0 else "FAIL",
            str(unclassified),
            "Every event is first, consecutive retry, or revisit",
            "critical",
            "Ensures subgroup counts form an exhaustive, exclusive partition.",
        )
    )
    negative_time_gaps = int(
        (events["seconds_since_previous_submission"].dropna() < 0).sum()
    )
    checks.append(
        QualityCheck(
            "within_user_temporal_order",
            "PASS" if negative_time_gaps == 0 else "FAIL",
            str(negative_time_gaps),
            "0 negative within-user time gaps",
            "critical",
            "Protects next-response evaluation from future information.",
        )
    )

    tables = summarize(events)
    summary = dataset_summary(events, checks)
    quality_df = pd.DataFrame(asdict(check) for check in checks)

    output_columns = [
        "submission_id",
        "global_time_index",
        "user_id",
        "problem_id",
        "timestamp",
        "raw_result",
        "label",
        "has_judge_details",
        "language",
        "user_event_index",
        "user_sequence_length",
        "attempt_index",
        "attempt_bucket",
        "attempt_type",
        "is_first_attempt",
        "is_repeat_attempt",
        "is_consecutive_retry",
        "is_revisit",
        "has_prior_user_history",
        "is_max1000_target",
        "previous_problem_id",
        "previous_label",
        "previous_same_label",
        "previous_same_raw_result",
        "seconds_since_previous_submission",
        "seconds_since_previous_same_problem",
        "length_group",
        "split",
    ]
    events[output_columns].to_csv(output_dir / "attempt_aware_submissions.csv", index=False)
    quality_df.to_csv(output_dir / "quality_checks.csv", index=False)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_markdown_report(output_dir / "AUDIT_REPORT.md", summary, tables, checks)

    failed = quality_df[quality_df["status"] == "FAIL"]
    if not failed.empty:
        raise RuntimeError(
            "Critical data-quality checks failed: " + ", ".join(failed["check"].tolist())
        )
    return summary


def main() -> None:
    args = parse_args()
    summary = run(args.raw_submissions, args.pdkt_sequence, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Artifacts written to: {args.output_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
