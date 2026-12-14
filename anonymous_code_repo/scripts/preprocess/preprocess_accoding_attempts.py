#!/usr/bin/env python3
"""Stream ACcoding SQL into the attempt-aware PKT event format.

The public ACcoding dump has no submission timestamp. Its auto-increment
submission id is therefore used only to recover event order, never elapsed
time. Pending judge states (WT/JG) and rows without a user/problem are removed.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


INSERT_PREFIX = "INSERT INTO `submissions` VALUES ("
PENDING_RESULTS = {"WT", "JG"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--minimum-user-events", type=int, default=2)
    parser.add_argument("--maximum-user-events", type=int)
    parser.add_argument("--max-users", type=int)
    parser.add_argument("--sample-seed", type=int, default=2026)
    return parser.parse_args()


def parse_insert(line: str):
    if not line.startswith(INSERT_PREFIX):
        return None
    payload = line[len(INSERT_PREFIX):].rstrip("\r\n")
    if not payload.endswith(");"):
        raise ValueError("malformed INSERT terminator")
    payload = payload[:-2]
    left, creator, problem, contest = payload.rsplit(", ", 3)
    fields = left.split(", ", 7)
    if len(fields) != 8:
        raise ValueError("malformed INSERT fields")
    submission_id, language, result, score = fields[:4]
    creator_id = None if creator == "NULL" else int(creator)
    problem_id = None if problem == "NULL" else int(problem)
    contest_id = None if contest == "NULL" else int(contest)
    return (
        int(submission_id), language.strip("'"), result.strip("'"),
        None if score == "NULL" else float(score), creator_id, problem_id,
        contest_id,
    )


def load_sql(archive: Path, database: sqlite3.Connection) -> dict[str, int]:
    database.execute("PRAGMA journal_mode=OFF")
    database.execute("PRAGMA synchronous=OFF")
    database.execute("PRAGMA temp_store=MEMORY")
    database.execute(
        """CREATE TABLE events (
        submission_id INTEGER PRIMARY KEY,
        source_user_id INTEGER,
        source_problem_id INTEGER,
        language TEXT,
        raw_result TEXT,
        score REAL,
        contest_id INTEGER
        )"""
    )
    counters = Counter()
    batch = []
    with zipfile.ZipFile(archive) as handle:
        with handle.open("submissions.sql") as raw:
            for line_number, encoded in enumerate(raw, start=1):
                line = encoded.decode("utf-8")
                if not line.startswith(INSERT_PREFIX):
                    continue
                counters["insert_lines"] += 1
                try:
                    row = parse_insert(line)
                except Exception as exc:
                    raise ValueError(f"line {line_number}: {exc}") from exc
                if row[4] is None or row[5] is None:
                    counters["missing_user_or_problem"] += 1
                    continue
                if row[2] in PENDING_RESULTS:
                    counters["pending_result"] += 1
                    continue
                batch.append(row)
                if len(batch) >= 10000:
                    database.executemany(
                        "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?)",
                        [(r[0], r[4], r[5], r[1], r[2], r[3], r[6]) for r in batch],
                    )
                    counters["valid_terminal_rows"] += len(batch)
                    batch.clear()
                    if counters["valid_terminal_rows"] % 500000 == 0:
                        print(f"parsed={counters['valid_terminal_rows']:,}", flush=True)
    if batch:
        database.executemany(
            "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(r[0], r[4], r[5], r[1], r[2], r[3], r[6]) for r in batch],
        )
        counters["valid_terminal_rows"] += len(batch)
    database.commit()
    database.execute("CREATE INDEX events_user_order ON events(source_user_id, submission_id)")
    database.execute("CREATE INDEX events_problem ON events(source_problem_id)")
    return dict(counters)


def student_splits(users: list[int], seed: int) -> dict[int, str]:
    values = np.asarray(users, dtype=np.int64)
    train, held_out = train_test_split(values, test_size=0.2, random_state=seed)
    validation, test = train_test_split(held_out, test_size=0.5, random_state=seed)
    mapping = {int(value): "train" for value in train}
    mapping.update({int(value): "val" for value in validation})
    mapping.update({int(value): "test" for value in test})
    return mapping


def length_groups(user_lengths: dict[int, int]) -> dict[int, str]:
    ordered = sorted(user_lengths, key=lambda user: (user_lengths[user], user))
    total = len(ordered)
    result = {}
    for rank, user in enumerate(ordered, start=1):
        percentile = rank / total
        result[user] = "short" if percentile <= 1 / 3 else "medium" if percentile <= 2 / 3 else "long"
    return result


def export_events(database: sqlite3.Connection, output: Path, split_seed: int,
                  minimum_user_events: int, maximum_user_events: int | None,
                  max_users: int | None, sample_seed: int) -> dict[str, object]:
    upper = "" if maximum_user_events is None else " AND COUNT(*) <= ?"
    parameters = (minimum_user_events,) if maximum_user_events is None else (
        minimum_user_events, maximum_user_events,
    )
    length_rows = database.execute(
        "SELECT source_user_id, COUNT(*) FROM events GROUP BY source_user_id "
        f"HAVING COUNT(*) >= ?{upper} ORDER BY source_user_id",
        parameters,
    ).fetchall()
    user_lengths = {int(user): int(count) for user, count in length_rows}
    eligible_user_count = len(user_lengths)
    users = np.asarray(list(user_lengths), dtype=np.int64)
    if max_users is not None and len(users) > max_users:
        rng = np.random.default_rng(sample_seed)
        users = np.sort(rng.choice(users, size=max_users, replace=False))
        user_lengths = {int(user): user_lengths[int(user)] for user in users}
    users = [int(user) for user in users]
    if len(users) < 10:
        raise RuntimeError("too few eligible users")
    splits = student_splits(users, split_seed)
    groups = length_groups(user_lengths)
    user_map = {source: index + 1 for index, source in enumerate(users)}

    database.execute("CREATE TEMP TABLE eligible_users(source_user_id INTEGER PRIMARY KEY)")
    database.executemany("INSERT INTO eligible_users VALUES (?)", [(user,) for user in users])
    problem_rows = database.execute(
        "SELECT DISTINCT source_problem_id FROM events JOIN eligible_users USING(source_user_id) ORDER BY source_problem_id"
    ).fetchall()
    problem_map = {int(row[0]): index + 1 for index, row in enumerate(problem_rows)}

    fieldnames = [
        "submission_id", "global_time_index", "user_id", "source_user_id", "problem_id",
        "source_problem_id", "timestamp", "score_fraction", "raw_result", "label",
        "has_judge_details", "language", "source_timestep", "user_event_index",
        "user_sequence_length", "attempt_index", "attempt_bucket", "attempt_type",
        "is_first_attempt", "is_repeat_attempt", "is_consecutive_retry", "is_revisit",
        "has_prior_user_history", "is_max1000_target", "previous_problem_id", "previous_label",
        "previous_same_label", "previous_same_raw_result", "seconds_since_previous_submission",
        "seconds_since_previous_same_problem", "length_group", "split",
    ]
    pair_count = defaultdict(int)
    previous_problem = {}
    previous_label = {}
    previous_same_label = {}
    previous_same_result = {}
    counters = Counter()
    split_counts = Counter()
    result_counts = Counter()
    pair_keys = set()

    query = """SELECT e.submission_id, e.source_user_id, e.source_problem_id,
                      e.language, e.raw_result, e.score, e.contest_id
               FROM events e JOIN eligible_users u USING(source_user_id)
               ORDER BY e.source_user_id, e.submission_id"""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for submission_id, source_user, source_problem, language, raw_result, score, contest_id in database.execute(query):
            source_user = int(source_user)
            source_problem = int(source_problem)
            user_id = user_map[source_user]
            problem_id = problem_map[source_problem]
            pair = (source_user, source_problem)
            pair_count[pair] += 1
            attempt_index = pair_count[pair]
            event_index = counters[("user_events", source_user)] + 1
            counters[("user_events", source_user)] = event_index
            label = int(raw_result == "AC")
            first = int(attempt_index == 1)
            repeat = 1 - first
            consecutive = int(repeat and previous_problem.get(source_user) == source_problem)
            revisit = int(repeat and not consecutive)
            attempt_type = "first_for_student_problem" if first else "consecutive_retry" if consecutive else "revisit"
            attempt_bucket = str(attempt_index) if attempt_index <= 5 else "6+"
            writer.writerow({
                "submission_id": f"a{submission_id:09d}",
                "global_time_index": submission_id - 1,
                "user_id": user_id,
                "source_user_id": source_user,
                "problem_id": problem_id,
                "source_problem_id": source_problem,
                "timestamp": "",
                "score_fraction": "" if score is None else score,
                "raw_result": raw_result,
                "label": label,
                "has_judge_details": 0,
                "language": language,
                "source_timestep": submission_id,
                "user_event_index": event_index,
                "user_sequence_length": user_lengths[source_user],
                "attempt_index": attempt_index,
                "attempt_bucket": attempt_bucket,
                "attempt_type": attempt_type,
                "is_first_attempt": first,
                "is_repeat_attempt": repeat,
                "is_consecutive_retry": consecutive,
                "is_revisit": revisit,
                "has_prior_user_history": int(event_index > 1),
                "is_max1000_target": int(event_index > 1 and event_index > user_lengths[source_user] - 1000),
                "previous_problem_id": "" if source_user not in previous_problem else problem_map[previous_problem[source_user]],
                "previous_label": previous_label.get(source_user, ""),
                "previous_same_label": previous_same_label.get(pair, ""),
                "previous_same_raw_result": previous_same_result.get(pair, ""),
                "seconds_since_previous_submission": "",
                "seconds_since_previous_same_problem": "",
                "length_group": groups[source_user],
                "split": splits[source_user],
            })
            previous_problem[source_user] = source_problem
            previous_label[source_user] = label
            previous_same_label[pair] = label
            previous_same_result[pair] = raw_result
            pair_keys.add(pair)
            counters["submissions"] += 1
            counters["correct"] += label
            counters["first"] += first
            counters["repeat"] += repeat
            counters["first_correct"] += first * label
            counters["repeat_correct"] += repeat * label
            counters["consecutive"] += consecutive
            counters["revisit"] += revisit
            split_counts[splits[source_user]] += 1
            result_counts[raw_result] += 1
            if counters["submissions"] % 500000 == 0:
                print(f"exported={counters['submissions']:,}", flush=True)

    total = counters["submissions"]
    first_total = counters["first"]
    repeat_total = counters["repeat"]
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "grain": "one terminal ACcoding submission",
        "ordering_protocol": "submission auto-increment id used only as within-user order; exact timestamps unavailable",
        "label_protocol": "label = 1 iff raw result is AC; pending WT/JG removed",
        "split_protocol": f"student-level 80/10/10 split with random_state={split_seed}",
        "minimum_user_events": minimum_user_events,
        "maximum_user_events": maximum_user_events,
        "eligible_users_before_sampling": eligible_user_count,
        "max_users": max_users,
        "student_sampling_protocol": (
            f"fixed student-level sample without replacement, seed={sample_seed}"
            if max_users is not None and eligible_user_count > max_users else "all eligible users"
        ),
        "submissions": total,
        "users": len(users),
        "problems": len(problem_map),
        "student_problem_pairs": len(pair_keys),
        "first_attempts": first_total,
        "repeat_attempts": repeat_total,
        "repeat_share": repeat_total / total,
        "consecutive_retries": counters["consecutive"],
        "revisits": counters["revisit"],
        "correct_rate": counters["correct"] / total,
        "mean_attempts_per_student_problem": total / len(pair_keys),
        "first_correct_rate": counters["first_correct"] / first_total,
        "repeat_correct_rate": counters["repeat_correct"] / repeat_total if repeat_total else None,
        "split_submission_counts": dict(split_counts),
        "result_counts": dict(result_counts),
        "timestamp_available": False,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    database_path = args.output_dir / "accoding_extract.sqlite"
    if database_path.exists():
        database_path.unlink()
    database = sqlite3.connect(database_path)
    raw_counts = load_sql(args.input, database)
    summary = export_events(
        database, args.output_dir / "attempt_aware_submissions.csv",
        args.split_seed, args.minimum_user_events, args.maximum_user_events,
        args.max_users, args.sample_seed,
    )
    summary["raw_parse_counts"] = raw_counts
    (args.output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = f"""# ACcoding attempt-aware data audit

## Outcome

- Valid submissions: {summary['submissions']:,}
- Eligible users: {summary['users']:,}
- Problems: {summary['problems']:,}
- Repeat share: {100 * summary['repeat_share']:.2f}%
- Correct rate: {100 * summary['correct_rate']:.2f}%

## Protocol

- Correct means raw judge result `AC`; unfinished `WT/JG` records are excluded.
- Users with fewer than {args.minimum_user_events} terminal submissions are excluded.
- Users above the configured maximum sequence length are excluded before sampling.
- If needed, users are sampled without replacement with the recorded fixed seed.
- The auto-increment submission id is used only for event order.
- The public dump has no submission timestamp, so elapsed-time features are unavailable.
- Train/validation/test are disjoint student-level 80/10/10 splits.
"""
    (args.output_dir / "AUDIT_REPORT.md").write_text(report, encoding="utf-8")
    database.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
