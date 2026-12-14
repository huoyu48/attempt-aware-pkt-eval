#!/usr/bin/env python3
"""Compute EAIT supplementary tables from frozen context_200 predictions:
1. Pairwise model-difference student-level paired bootstrap for E_same.
2. Matching quality & neutralized-history raw correctness balance across arms.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

KT_ROOT = Path(".")
if str(KT_ROOT) not in sys.path:
    sys.path.insert(0, str(KT_ROOT))

from experiments.run_intervention_aware_retraining import (
    CONFIGS,
    matched_different_response_selection,
)
from experiments.summarize_source_model_specificity import (
    DATASETS,
    MODELS,
    load_ensemble,
)

OUT_DIR = Path("./supplementary_results")
PROTOCOLS = ("all_targets", "strict_equal_match")
REPLICATES = 2000
BOOTSTRAP_SEED = 20261202


def compute_e_same(df: pd.DataFrame, model: str) -> float:
    y = df["label"].to_numpy()
    auc_same = roc_auc_score(y, df[f"score_same_{model}"].to_numpy())
    auc_matched = roc_auc_score(y, df[f"score_matched_{model}"].to_numpy())
    return float(auc_matched - auc_same)


def run_model_diff_bootstrap() -> tuple[pd.DataFrame, pd.DataFrame]:
    pair_rows = []
    grand_rows = []
    pairs = list(itertools.combinations(MODELS, 2))
    # Reverse so higher-capacity models are typically first (e.g. SimpleKT - AKT)
    ordered_pairs = [(b, a) for (a, b) in pairs]

    for p_idx, protocol in enumerate(PROTOCOLS):
        dataset_draws: dict[str, dict[tuple[str, str], np.ndarray]] = {}
        dataset_point: dict[str, dict[tuple[str, str], float]] = {}

        for d_idx, dataset in enumerate(DATASETS):
            merged: pd.DataFrame | None = None
            for model in MODELS:
                ens = load_ensemble(protocol, dataset, model)
                retry = ens[ens["is_repeat_attempt"].eq(1)][
                    ["submission_id", "user_id", "label", "score_same", "score_matched"]
                ].rename(
                    columns={
                        "score_same": f"score_same_{model}",
                        "score_matched": f"score_matched_{model}",
                    }
                )
                if merged is None:
                    merged = retry
                else:
                    merged = merged.merge(
                        retry,
                        on=["submission_id", "user_id", "label"],
                        how="inner",
                        validate="one_to_one",
                    )
            assert merged is not None

            point_es = {m: compute_e_same(merged, m) for m in MODELS}
            dataset_point[dataset] = {
                (m1, m2): point_es[m1] - point_es[m2] for (m1, m2) in ordered_pairs
            }

            students = merged["user_id"].drop_duplicates().to_numpy()
            groups = {
                uid: grp.reset_index(drop=True)
                for uid, grp in merged.groupby("user_id", sort=False)
            }
            rng = np.random.default_rng(BOOTSTRAP_SEED + p_idx * 100 + d_idx)

            draws = {pair: np.full(REPLICATES, np.nan) for pair in ordered_pairs}
            for rep in range(REPLICATES):
                sampled = rng.choice(students, size=len(students), replace=True)
                boot = pd.concat([groups[s] for s in sampled], ignore_index=True)
                if boot["label"].nunique() < 2:
                    continue
                y = boot["label"].to_numpy()
                es = {}
                for m in MODELS:
                    auc_s = roc_auc_score(y, boot[f"score_same_{m}"].to_numpy())
                    auc_m = roc_auc_score(y, boot[f"score_matched_{m}"].to_numpy())
                    es[m] = auc_m - auc_s
                for m1, m2 in ordered_pairs:
                    draws[(m1, m2)][rep] = es[m1] - es[m2]

            dataset_draws[dataset] = draws
            for m1, m2 in ordered_pairs:
                valid = draws[(m1, m2)]
                valid = valid[~np.isnan(valid)]
                diff = dataset_point[dataset][(m1, m2)]
                ci_low = float(np.quantile(valid, 0.025))
                ci_high = float(np.quantile(valid, 0.975))
                pair_rows.append(
                    {
                        "protocol": protocol,
                        "dataset": dataset,
                        "contrast": f"{m1} - {m2}",
                        "e_same_1_pp": 100.0 * point_es[m1],
                        "e_same_2_pp": 100.0 * point_es[m2],
                        "diff_pp": 100.0 * diff,
                        "ci_low_pp": 100.0 * ci_low,
                        "ci_high_pp": 100.0 * ci_high,
                        "excludes_zero": bool(ci_low > 0 or ci_high < 0),
                        "valid_replicates": int(len(valid)),
                    }
                )

        # Grand mean across the 3 datasets for each pair
        for m1, m2 in ordered_pairs:
            stacked = np.vstack([dataset_draws[d][(m1, m2)] for d in DATASETS])
            mean_draws = np.nanmean(stacked, axis=0)
            valid_mean = mean_draws[~np.isnan(mean_draws)]
            point_mean = float(np.mean([dataset_point[d][(m1, m2)] for d in DATASETS]))
            ci_low = float(np.quantile(valid_mean, 0.025))
            ci_high = float(np.quantile(valid_mean, 0.975))
            grand_rows.append(
                {
                    "protocol": protocol,
                    "contrast": f"{m1} - {m2}",
                    "mean_diff_pp": 100.0 * point_mean,
                    "ci_low_pp": 100.0 * ci_low,
                    "ci_high_pp": 100.0 * ci_high,
                    "excludes_zero": bool(ci_low > 0 or ci_high < 0),
                    "valid_replicates": int(len(valid_mean)),
                }
            )

    return pd.DataFrame(pair_rows), pd.DataFrame(grand_rows)


def run_matching_balance() -> pd.DataFrame:
    rows = []
    max_seq_len = 200
    for protocol in PROTOCOLS:
        for dataset in DATASETS:
            events = pd.read_csv(CONFIGS[dataset], dtype={"submission_id": str})
            test = events[events["split"].eq("test")].sort_values(
                ["user_id", "user_event_index"], kind="stable"
            )
            n_targets = 0
            n_fully_matched = 0
            same_k_list = []
            matched_k_list = []
            dist_mean_list = []
            dist_max_list = []
            same_pos_rate_list = []
            diff_pos_rate_list = []
            same_recency_list = []
            diff_recency_list = []

            total_same_entries = 0
            total_same_pos = 0
            total_diff_entries = 0
            total_diff_pos = 0

            for _, group in test.groupby("user_id", sort=False):
                group = group.reset_index(drop=True)
                problems = group["problem_id"].astype(np.int64).to_numpy()
                labels = group["label"].astype(np.float64).to_numpy()
                is_repeat = group["is_repeat_attempt"].astype(np.int8).to_numpy()
                is_max1000 = group["is_max1000_target"].astype(np.int8).to_numpy()

                for idx in range(1, len(group)):
                    if is_max1000[idx] != 1 or is_repeat[idx] != 1:
                        continue
                    start = max(0, idx - max_seq_len)
                    hist_p = problems[start:idx]
                    hist_r = labels[start:idx]
                    target_p = int(problems[idx])
                    same_mask = hist_p == target_p
                    same_k = int(same_mask.sum())
                    avail_diff = int((hist_p != target_p).sum())
                    if protocol == "strict_equal_match" and same_k > avail_diff:
                        continue

                    n_targets += 1
                    if same_k <= avail_diff:
                        n_fully_matched += 1
                    if same_k == 0:
                        continue

                    matched_mask, distances = matched_different_response_selection(
                        hist_p, target_p
                    )
                    matched_k = int(matched_mask.sum())
                    same_k_list.append(same_k)
                    matched_k_list.append(matched_k)
                    if len(distances):
                        dist_mean_list.append(float(distances.mean()))
                        dist_max_list.append(int(distances.max()))

                    same_vals = hist_r[same_mask]
                    diff_vals = hist_r[matched_mask]
                    total_same_entries += len(same_vals)
                    total_same_pos += int(same_vals.sum())
                    same_pos_rate_list.append(float(same_vals.mean()))
                    # Distance from target (1 = immediately preceding)
                    win_len = len(hist_p)
                    same_recency_list.append(float(np.mean(win_len - np.flatnonzero(same_mask))))
                    if len(diff_vals):
                        total_diff_entries += len(diff_vals)
                        total_diff_pos += int(diff_vals.sum())
                        diff_pos_rate_list.append(float(diff_vals.mean()))
                        diff_recency_list.append(
                            float(np.mean(win_len - np.flatnonzero(matched_mask)))
                        )

            rows.append(
                {
                    "protocol": protocol,
                    "dataset": dataset,
                    "retry_targets": n_targets,
                    "fully_matched_share": n_fully_matched / n_targets,
                    "mean_same_k": float(np.mean(same_k_list)),
                    "median_same_k": float(np.median(same_k_list)),
                    "mean_matched_k": float(np.mean(matched_k_list)),
                    "median_dist_mean": float(np.median(dist_mean_list)),
                    "p90_dist_max": float(np.quantile(dist_max_list, 0.9)),
                    "same_neutralized_micro_pass_rate": total_same_pos / total_same_entries,
                    "diff_neutralized_micro_pass_rate": total_diff_pos / total_diff_entries,
                    "same_neutralized_target_mean_pass_rate": float(np.mean(same_pos_rate_list)),
                    "diff_neutralized_target_mean_pass_rate": float(np.mean(diff_pos_rate_list)),
                    "same_mean_recency_steps": float(np.mean(same_recency_list)),
                    "diff_mean_recency_steps": float(np.mean(diff_recency_list)),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pair_df, grand_df = run_model_diff_bootstrap()
    balance_df = run_matching_balance()

    pair_df.to_csv(OUT_DIR / "model_diff_bootstrap_by_dataset.csv", index=False)
    grand_df.to_csv(OUT_DIR / "model_diff_bootstrap_grand_mean.csv", index=False)
    balance_df.to_csv(OUT_DIR / "matching_quality_and_balance.csv", index=False)

    print("=== Model-Difference Bootstrap (Grand Mean) ===")
    print(grand_df.to_string(index=False))
    print("\n=== Significant Pairwise Contrasts (CI excludes 0) ===")
    sig = pair_df[pair_df["excludes_zero"]]
    print(sig.to_string(index=False))
    print("\n=== Matching Quality & Neutralized-Entry Balance ===")
    print(balance_df.to_string(index=False))


if __name__ == "__main__":
    main()
