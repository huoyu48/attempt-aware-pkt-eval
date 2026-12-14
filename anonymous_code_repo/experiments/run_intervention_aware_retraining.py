#!/usr/bin/env python3
"""Retrain explicit-query KT models with target-conditioned same-problem response hiding."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pykt_source_models import (
    MODEL_REGISTRY,
    NEUTRAL_RESPONSE_MODES,
    SOURCE_COMMIT,
    SOURCE_MODEL_CONFIGS,
    build_source_attempt_model,
)

CONFIGS = {
    "bepkt": ROOT / "data" / "processed" / "bepkt" / "attempt_aware" / "attempt_aware_submissions.csv",
    "codeworkout": ROOT / "data" / "processed" / "codeworkout" / "attempt_aware" / "attempt_aware_submissions.csv",
    "accoding": ROOT / "data" / "processed" / "accoding" / "cohort1000" / "attempt_aware_submissions.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=CONFIGS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", choices=MODEL_REGISTRY, default=list(MODEL_REGISTRY))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument(
        "--max-seq-len", type=int, default=200,
        help="Source-model primary context length; 200 matches pyKT's standard training configuration.",
    )
    parser.add_argument(
        "--training-variant",
        choices=[
            "control",
            "neutralize_same_response",
            "neutralize_matched_different_response",
        ],
        default="neutralize_same_response",
    )
    parser.add_argument(
        "--neutral-response-mode",
        choices=NEUTRAL_RESPONSE_MODES,
        default="interpolate",
        help=(
            "interpolate uses the fixed 0.5 embedding midpoint; learned_mask "
            "uses a trainable neutral response representation initialized at "
            "the same midpoint"
        ),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--batch-profile",
        choices=["auto", "conservative"],
        default="auto",
        help="auto probes the largest safe batch for each model and length bucket on the active GPU",
    )
    parser.add_argument(
        "--sample-protocol",
        choices=["all_targets", "strict_equal_match"],
        default="all_targets",
        help="strict_equal_match removes targets whose non-target history is too short for exact count matching",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-recovery", action="store_true",
                        help="Skip comparison with frozen local artifacts (useful on compute workers)")
    parser.add_argument("--run-tag", help="Optional subdirectory for pilots that must not count as final runs")
    parser.add_argument("--force", action="store_true", help="Rerun completed model artifacts")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    """Resolve the requested device without relying on removed legacy scripts."""

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")
    return device


def matched_different_response_selection(
    history_problem: np.ndarray, target_problem: int
) -> tuple[np.ndarray, np.ndarray]:
    """Select non-target-problem positions matched to the amount and timing of target history.

    The negative control neutralizes the same number of responses as the main
    same-problem intervention whenever enough different-problem history exists.
    Candidates closest to any same-problem position are selected first; ties
    prefer the more recent candidate.  This is deterministic and target-specific.
    """

    history_problem = np.asarray(history_problem)
    mask = np.zeros(len(history_problem), dtype=bool)
    same_positions = np.flatnonzero(history_problem == target_problem)
    different_positions = np.flatnonzero(history_problem != target_problem)
    selected_count = min(len(same_positions), len(different_positions))
    if selected_count == 0:
        return mask, np.empty(0, dtype=np.int64)
    distances = np.min(
        np.abs(different_positions[:, None] - same_positions[None, :]), axis=1
    )
    order = np.lexsort((-different_positions, distances))
    selected = different_positions[order[:selected_count]]
    mask[selected] = True
    return mask, distances[order[:selected_count]].astype(np.int64)


def matched_different_response_mask(
    history_problem: np.ndarray, target_problem: int
) -> np.ndarray:
    return matched_different_response_selection(history_problem, target_problem)[0]


class NeutralizedTargetDataset(Dataset):
    """One next-response target per row with target-conditioned response neutralization."""

    def __init__(self, events: pd.DataFrame, split: str, max_seq_len: int,
                 training_variant: str, sample_protocol: str = "all_targets",
                 smoke: bool = False) -> None:
        self.max_seq_len = max_seq_len
        self.training_variant = training_variant
        self.sequences: list[dict[str, object]] = []
        self.targets: list[tuple[int, int]] = []
        subset = events[events["split"].eq(split)].sort_values(
            ["user_id", "user_event_index"], kind="stable"
        )
        for user_id, group in subset.groupby("user_id", sort=False):
            sequence_index = len(self.sequences)
            group = group.reset_index(drop=True)
            self.sequences.append({
                "user_id": int(user_id),
                "problems": group["problem_id"].astype(np.int64).to_numpy(),
                "original_problems": group.get(
                    "original_problem_id", group["problem_id"]
                ).astype(np.int64).to_numpy(),
                "labels": group["label"].astype(np.float32).to_numpy(),
                "submission_ids": group["submission_id"].astype(str).to_numpy(),
                "is_first_attempt": group["is_first_attempt"].astype(np.int8).to_numpy(),
                "is_repeat_attempt": group["is_repeat_attempt"].astype(np.int8).to_numpy(),
                "is_consecutive_retry": group["is_consecutive_retry"].astype(np.int8).to_numpy(),
                "is_revisit": group["is_revisit"].astype(np.int8).to_numpy(),
                "is_max1000_target": group["is_max1000_target"].astype(np.int8).to_numpy(),
            })
            for target_index in range(1, len(group)):
                if split == "test" and group.loc[target_index, "is_max1000_target"] != 1:
                    continue
                if sample_protocol == "strict_equal_match":
                    start = max(0, target_index - self.max_seq_len)
                    history = self.sequences[-1]["problems"][start:target_index]
                    target_problem = int(self.sequences[-1]["problems"][target_index])
                    same_count = int(np.sum(history == target_problem))
                    different_count = int(np.sum(history != target_problem))
                    if same_count > different_count:
                        continue
                self.targets.append((sequence_index, target_index))
        if smoke:
            self.targets = self.targets[: min(256, len(self.targets))]

    def __len__(self) -> int:
        return len(self.targets)

    def history_length(self, index: int) -> int:
        _, target_index = self.targets[index]
        return min(target_index, self.max_seq_len)

    def __getitem__(self, index: int):
        sequence_index, target_index = self.targets[index]
        row = self.sequences[sequence_index]
        start = max(0, target_index - self.max_seq_len)
        history_problem = row["problems"][start:target_index].copy()
        history_response = row["labels"][start:target_index].copy()
        target_problem = int(row["problems"][target_index])
        same_history_count = int(np.sum(history_problem == target_problem))
        available_different_history_count = int(np.sum(history_problem != target_problem))
        matched_mask, matched_distances = matched_different_response_selection(
            history_problem, target_problem
        )
        neutralized_history_count = 0
        if self.training_variant == "neutralize_same_response":
            intervention_mask = history_problem == target_problem
            history_response[intervention_mask] = 0.5
            neutralized_history_count = int(intervention_mask.sum())
        elif self.training_variant == "neutralize_matched_different_response":
            intervention_mask = matched_mask
            history_response[intervention_mask] = 0.5
            neutralized_history_count = int(intervention_mask.sum())
        metadata = {
            "submission_id": str(row["submission_ids"][target_index]),
            "user_id": int(row["user_id"]), "label": int(row["labels"][target_index]),
            "problem_id": int(row["original_problems"][target_index]),
            "source_problem_id": target_problem,
            "is_first_attempt": int(row["is_first_attempt"][target_index]),
            "is_repeat_attempt": int(row["is_repeat_attempt"][target_index]),
            "is_consecutive_retry": int(row["is_consecutive_retry"][target_index]),
            "is_revisit": int(row["is_revisit"][target_index]),
            "same_history_count": same_history_count,
            "available_different_history_count": available_different_history_count,
            "neutralized_history_count": neutralized_history_count,
            "neutralization_match_fraction": (
                neutralized_history_count / same_history_count
                if same_history_count > 0
                else 1.0
            ),
            "matched_control_count": int(matched_mask.sum()),
            "matched_control_fraction": (
                int(matched_mask.sum()) / same_history_count
                if same_history_count > 0
                else 1.0
            ),
            "is_fully_count_matched": int(
                same_history_count <= available_different_history_count
            ),
            "unmatched_history_count": max(
                0, same_history_count - available_different_history_count
            ),
            "matched_distance_mean": (
                float(matched_distances.mean()) if len(matched_distances) else np.nan
            ),
            "matched_distance_max": (
                int(matched_distances.max()) if len(matched_distances) else -1
            ),
        }
        hp = torch.tensor(history_problem, dtype=torch.long)
        hr = torch.tensor(history_response, dtype=torch.float32)
        tp = torch.full_like(hp, target_problem)
        return hp, hr, tp, torch.tensor(metadata["label"], dtype=torch.float32), metadata


def collate(batch):
    max_len = max(len(row[0]) for row in batch)
    size = len(batch)
    hp = torch.zeros(size, max_len, dtype=torch.long)
    hr = torch.zeros(size, max_len, dtype=torch.float32)
    tp = torch.zeros(size, max_len, dtype=torch.long)
    mask = torch.zeros(size, max_len, dtype=torch.bool)
    target = torch.zeros(size, dtype=torch.float32)
    lengths = torch.zeros(size, dtype=torch.long)
    metadata = []
    for index, (problem, response, query, label, meta) in enumerate(batch):
        length = len(problem)
        hp[index, :length] = problem
        hr[index, :length] = response
        tp[index, :length] = query
        mask[index, :length] = True
        target[index] = label
        lengths[index] = length
        metadata.append(meta)
    return hp, hr, tp, mask, target, lengths, metadata


class SourceLengthBucketSampler:
    """Length buckets with model-specific batch capacities."""

    def __init__(self, lengths: list[int], shuffle: bool, batch_sizes: tuple[int, int, int]):
        self.lengths = lengths
        self.shuffle = shuffle
        self.batch_sizes = batch_sizes

    def batch_size(self, length: int) -> int:
        if length <= 64:
            return self.batch_sizes[0]
        if length <= 200:
            return self.batch_sizes[1]
        return self.batch_sizes[2]

    def batches(self) -> list[list[int]]:
        indices = sorted(range(len(self.lengths)), key=self.lengths.__getitem__)
        batches: list[list[int]] = []
        offset = 0
        while offset < len(indices):
            size = self.batch_size(self.lengths[indices[offset]])
            batches.append(indices[offset: offset + size])
            offset += size
        return batches

    def __iter__(self):
        batches = self.batches()
        if self.shuffle:
            for batch in batches:
                random.shuffle(batch)
            random.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return len(self.batches())


CONSERVATIVE_BATCH_SIZES = (32, 16, 8)
PROFILE_CANDIDATES = {
    "DKT": ((64, 128, 256, 512, 1024), (32, 64, 128, 256, 512), (8, 16, 32, 64, 128, 256)),
    "SAKT": ((32, 64, 128, 256, 512), (16, 32, 64, 128, 256), (4, 8, 16, 32, 64)),
    "AKT": ((16, 32, 64, 128, 256), (8, 16, 32, 64, 128), (2, 4, 8, 16, 24, 32, 48)),
    "SimpleKT": ((16, 32, 64, 128, 256), (8, 16, 32, 64, 128), (2, 4, 8, 16, 24, 32, 48)),
}


def make_loader(
    dataset: NeutralizedTargetDataset, shuffle: bool,
    batch_sizes: tuple[int, int, int] = CONSERVATIVE_BATCH_SIZES,
) -> DataLoader:
    lengths = [dataset.history_length(index) for index in range(len(dataset))]
    return DataLoader(
        dataset,
        batch_sampler=SourceLengthBucketSampler(lengths, shuffle=shuffle, batch_sizes=batch_sizes),
        collate_fn=collate,
    )


def intervention_diagnostics(
    datasets: dict[str, NeutralizedTargetDataset],
) -> pd.DataFrame:
    """Summarize how closely the placebo matches same-problem intervention volume."""

    selectors = {
        "all_attempts": lambda meta: True,
        "first_for_student_problem": lambda meta: meta["is_first_attempt"] == 1,
        "repeat_attempts": lambda meta: meta["is_repeat_attempt"] == 1,
        "consecutive_retry": lambda meta: meta["is_consecutive_retry"] == 1,
        "revisit": lambda meta: meta["is_revisit"] == 1,
    }
    rows: list[dict[str, object]] = []
    for split, dataset in datasets.items():
        counters = {
            subgroup: {
                "targets": 0,
                "targets_with_same_history": 0,
                "fully_matched_targets": 0,
                "same_history": 0,
                "neutralized_history": 0,
                "match_fraction_sum": 0.0,
                "same_counts": [],
                "unmatched_counts": [],
                "match_fractions": [],
                "distance_means": [],
                "distance_maxes": [],
            }
            for subgroup in selectors
        }
        for index in range(len(dataset)):
            metadata = dataset[index][-1]
            for subgroup, selector in selectors.items():
                if not selector(metadata):
                    continue
                counter = counters[subgroup]
                counter["targets"] += 1
                same_count = int(metadata["same_history_count"])
                neutralized_count = int(metadata["matched_control_count"])
                match_fraction = float(metadata["matched_control_fraction"])
                counter["targets_with_same_history"] += int(same_count > 0)
                counter["fully_matched_targets"] += int(
                    same_count > 0 and neutralized_count == same_count
                )
                counter["same_history"] += same_count
                counter["neutralized_history"] += neutralized_count
                counter["match_fraction_sum"] += match_fraction
                if same_count > 0:
                    counter["same_counts"].append(same_count)
                    counter["unmatched_counts"].append(
                        int(metadata["unmatched_history_count"])
                    )
                    counter["match_fractions"].append(match_fraction)
                    if int(metadata["matched_control_count"]) > 0:
                        counter["distance_means"].append(
                            float(metadata["matched_distance_mean"])
                        )
                        counter["distance_maxes"].append(
                            int(metadata["matched_distance_max"])
                        )
        for subgroup, counter in counters.items():
            same_total = int(counter["same_history"])
            with_same = int(counter["targets_with_same_history"])
            rows.append(
                {
                    "split": split,
                    "subgroup": subgroup,
                    "targets": int(counter["targets"]),
                    "targets_with_same_history": with_same,
                    "fully_matched_targets": int(counter["fully_matched_targets"]),
                    "full_match_share_among_eligible": (
                        counter["fully_matched_targets"] / with_same if with_same else 1.0
                    ),
                    "same_history_count": same_total,
                    "matched_control_count": int(counter["neutralized_history"]),
                    "micro_match_fraction": (
                        counter["neutralized_history"] / same_total if same_total else 1.0
                    ),
                    "mean_target_match_fraction": (
                        counter["match_fraction_sum"] / counter["targets"]
                        if counter["targets"]
                        else np.nan
                    ),
                    "same_history_k_median": (
                        float(np.median(counter["same_counts"]))
                        if counter["same_counts"] else np.nan
                    ),
                    "same_history_k_p90": (
                        float(np.quantile(counter["same_counts"], 0.9))
                        if counter["same_counts"] else np.nan
                    ),
                    "unmatched_k_p90": (
                        float(np.quantile(counter["unmatched_counts"], 0.9))
                        if counter["unmatched_counts"] else np.nan
                    ),
                    "match_fraction_p10": (
                        float(np.quantile(counter["match_fractions"], 0.1))
                        if counter["match_fractions"] else np.nan
                    ),
                    "matched_distance_mean_median": (
                        float(np.median(counter["distance_means"]))
                        if counter["distance_means"] else np.nan
                    ),
                    "matched_distance_max_p90": (
                        float(np.quantile(counter["distance_maxes"], 0.9))
                        if counter["distance_maxes"] else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def final_predictions(model, batch, device: torch.device):
    hp, hr, tp, mask, target, lengths, metadata = batch
    predictions, regularization = model(
        hp.to(device), hr.to(device), tp.to(device), history_mask=mask.to(device)
    )
    return predictions, target.to(device), metadata, regularization


def training_loss(
    predictions: torch.Tensor,
    target: torch.Tensor,
    regularization: torch.Tensor,
) -> torch.Tensor:
    """Compute BCE in float32, which is supported by CPU, CUDA, and MPS."""
    return F.binary_cross_entropy(
        predictions.float(), target.float()
    ) + regularization.float()


def train_epoch(model, loader: DataLoader, optimizer, device: torch.device) -> float:
    model.train()
    losses = []
    for batch in loader:
        predictions, target, _, regularization = final_predictions(model, batch, device)
        loss = training_loss(predictions, target, regularization)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def predict(model, loader: DataLoader, device: torch.device) -> pd.DataFrame:
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            predictions, _, metadata, _ = final_predictions(model, batch, device)
            scores = predictions.cpu().numpy()
            for meta, score in zip(metadata, scores):
                rows.append({**meta, "score": float(score)})
    return pd.DataFrame(rows)


def auc(frame: pd.DataFrame) -> float:
    if frame.empty or frame["label"].nunique() < 2:
        return float("nan")
    return float(roc_auc_score(frame["label"], frame["score"]))


def subgroup_metrics(predictions: pd.DataFrame, model_name: str, seed: int) -> pd.DataFrame:
    selectors = {
        "all_attempts": np.ones(len(predictions), dtype=bool),
        "first_for_student_problem": predictions["is_first_attempt"].eq(1),
        "repeat_attempts": predictions["is_repeat_attempt"].eq(1),
        "consecutive_retry": predictions["is_consecutive_retry"].eq(1),
        "revisit": predictions["is_revisit"].eq(1),
    }
    rows = []
    for subgroup, mask in selectors.items():
        subset = predictions[mask]
        if subset.empty:
            continue
        rows.append({"model": model_name, "seed": seed, "subgroup": subgroup,
                     "targets": len(subset), "students": subset["user_id"].nunique(),
                     "correct_rate": subset["label"].mean(), "auc": auc(subset)})
    return pd.DataFrame(rows)


def _is_cuda_oom(error: RuntimeError) -> bool:
    message = str(error).lower()
    return "out of memory" in message or "cuda error: out of memory" in message


def profile_batch_sizes(
    model, name: str, dataset: NeutralizedTargetDataset, device: torch.device,
    profile: str,
) -> tuple[tuple[int, int, int], list[dict[str, int]]]:
    """Find the largest safe worst-case training batch for each length bucket."""

    if profile == "conservative" or device.type != "cuda":
        return CONSERVATIVE_BATCH_SIZES, []

    lengths = [dataset.history_length(index) for index in range(len(dataset))]
    bucket_indices = (
        [index for index, length in enumerate(lengths) if length <= 64],
        [index for index, length in enumerate(lengths) if 64 < length <= 200],
        [index for index, length in enumerate(lengths) if length > 200],
    )
    chosen = []
    records = []
    model.train()
    for bucket, indices in enumerate(bucket_indices):
        if not indices:
            chosen.append(CONSERVATIVE_BATCH_SIZES[bucket])
            continue
        anchor = max(indices, key=lengths.__getitem__)
        maximum_length = lengths[anchor]
        safe = 0
        for candidate in PROFILE_CANDIDATES[name][bucket]:
            try:
                torch.cuda.empty_cache()
                batch = collate([dataset[anchor] for _ in range(candidate)])
                predictions, target, _, regularization = final_predictions(model, batch, device)
                loss = training_loss(predictions, target, regularization)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                model.zero_grad(set_to_none=True)
                safe = candidate
                records.append({
                    "bucket": bucket, "max_history_length": maximum_length,
                    "batch_size": candidate, "status": "safe",
                })
            except RuntimeError as error:
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if not _is_cuda_oom(error):
                    raise
                records.append({
                    "bucket": bucket, "max_history_length": maximum_length,
                    "batch_size": candidate, "status": "oom",
                })
                break
        if safe == 0:
            raise RuntimeError(
                f"No safe CUDA batch found for {name}, bucket={bucket}, length={maximum_length}"
            )
        chosen.append(safe)
        print(
            f"  batch_profile {name} bucket={bucket} max_len={maximum_length} batch={safe}",
            flush=True,
        )
    torch.cuda.empty_cache()
    return tuple(chosen), records


def fit_model(name: str, n_problems: int, train_dataset: NeutralizedTargetDataset,
              val_dataset: NeutralizedTargetDataset,
              device: torch.device, seed: int, epochs: int, patience: int,
              learning_rate: float | None, max_seq_len: int, batch_profile: str,
              neutral_response_mode: str,
              batch_profile_cache: Path | None = None):
    set_seed(seed)
    model = build_source_attempt_model(
        name, n_problems, max_seq_len=max_seq_len,
        neutral_response_mode=neutral_response_mode,
    ).to(device)
    cached_profile = None
    if batch_profile == "auto" and batch_profile_cache and batch_profile_cache.exists():
        cached_profile = json.loads(batch_profile_cache.read_text())
        if (
            cached_profile.get("source_commit") != SOURCE_COMMIT
            or cached_profile.get("source_model_config") != SOURCE_MODEL_CONFIGS[name]
            or cached_profile.get("max_seq_len") != max_seq_len
            or cached_profile.get(
                "neutral_response_mode", "interpolate"
            ) != neutral_response_mode
        ):
            cached_profile = None
    if cached_profile is None:
        batch_sizes, batch_profile_records = profile_batch_sizes(
            model, name, train_dataset, device, batch_profile
        )
        if batch_profile == "auto" and batch_profile_cache and device.type == "cuda":
            batch_profile_cache.parent.mkdir(parents=True, exist_ok=True)
            batch_profile_cache.write_text(json.dumps({
                "source_commit": SOURCE_COMMIT,
                "source_model_config": SOURCE_MODEL_CONFIGS[name],
                "max_seq_len": max_seq_len,
                "neutral_response_mode": neutral_response_mode,
                "batch_sizes": batch_sizes,
                "batch_profile_records": batch_profile_records,
            }, ensure_ascii=False, indent=2))
    else:
        batch_sizes = tuple(cached_profile["batch_sizes"])
        batch_profile_records = cached_profile["batch_profile_records"]
        print(f"  batch_profile cache {name}: {batch_sizes}", flush=True)
    train_loader = make_loader(train_dataset, shuffle=True, batch_sizes=batch_sizes)
    val_loader = make_loader(val_dataset, shuffle=False, batch_sizes=batch_sizes)
    effective_learning_rate = model.learning_rate if learning_rate is None else learning_rate
    optimizer = torch.optim.Adam(model.parameters(), lr=effective_learning_rate)
    best_state = None
    best_auc = -float("inf")
    stale = 0
    history = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, device)
        validation = predict(model, val_loader, device)
        val_auc = auc(validation)
        history.append({"epoch": epoch, "train_loss": loss, "val_auc": val_auc})
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = copy.deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})
            stale = 0
        else:
            stale += 1
        print(
            f"  epoch={epoch:02d} train_loss={loss:.6f} val_auc={val_auc:.6f} "
            f"best_val_auc={best_auc:.6f} stale={stale}/{patience}",
            flush=True,
        )
        if stale >= patience:
            print(f"  early_stop epoch={epoch:02d}", flush=True)
            break
    if best_state is None:
        raise RuntimeError(f"{name} produced no valid checkpoint")
    model.load_state_dict(best_state)
    model.to(device)
    return model, {"model": name, "seed": seed, "best_val_auc": best_auc,
                   "source_commit": SOURCE_COMMIT,
                   "source_model_config": SOURCE_MODEL_CONFIGS[name],
                   "neutral_response_mode": neutral_response_mode,
                   "learning_rate": effective_learning_rate,
                   "batch_sizes": batch_sizes,
                   "batch_profile_records": batch_profile_records,
                   "epochs_ran": len(history), "seconds": time.time() - started, "history": history}


def main() -> None:
    args = parse_args()
    result_root = (
        ROOT / "results" / "current" / "source_intervention_retraining" /
        f"context_{args.max_seq_len}"
    )
    if args.neutral_response_mode == "learned_mask":
        result_root = result_root / "learned_mask"
    output = (
        result_root / args.sample_protocol / args.dataset / f"seed_{args.seed}"
    )
    if args.training_variant == "control":
        output = output / "target_query_control"
    elif args.training_variant == "neutralize_matched_different_response":
        output = output / "matched_different_response_control"
    if args.smoke:
        output = output / "smoke"
    if args.run_tag:
        output = output / args.run_tag
    output.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(CONFIGS[args.dataset])
    events["original_problem_id"] = events["problem_id"].astype(np.int64)
    problem_values = sorted(events["original_problem_id"].unique())
    problem_mapping = {problem_id: index for index, problem_id in enumerate(problem_values)}
    events["problem_id"] = events["original_problem_id"].map(problem_mapping).astype(np.int64)
    datasets = {split: NeutralizedTargetDataset(events, split, args.max_seq_len,
                                                args.training_variant,
                                                args.sample_protocol, args.smoke)
                for split in ("train", "val", "test")}
    diagnostics = intervention_diagnostics(datasets)
    diagnostics.insert(0, "training_variant", args.training_variant)
    diagnostics.to_csv(output / "intervention_diagnostics.csv", index=False)
    device = choose_device(args.device)
    epochs = 1 if args.smoke else args.epochs
    n_problems = len(problem_mapping)
    predictions = []
    metrics = []
    runs = []
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    for name in args.models:
        model_output = output / "models" / name.lower()
        model_prediction_path = model_output / "retrained_predictions.csv"
        model_metric_path = model_output / "retrained_metrics.csv"
        model_metadata_path = model_output / "run_metadata.json"
        if (not args.force and model_prediction_path.exists()
                and model_metric_path.exists() and model_metadata_path.exists()):
            print(f"Skipping completed source {name}: {model_prediction_path}", flush=True)
            predictions.append(pd.read_csv(model_prediction_path))
            metrics.append(pd.read_csv(model_metric_path))
            runs.append(json.loads(model_metadata_path.read_text()))
            continue
        print(f"Retraining {name} with {args.training_variant} target histories ({device})...")
        batch_profile_root = (
            ROOT / "results" / "current" / "source_intervention_retraining" /
            "batch_profiles"
        )
        if args.neutral_response_mode != "interpolate":
            batch_profile_root = batch_profile_root / args.neutral_response_mode
        model, run = fit_model(
            name, n_problems, datasets["train"], datasets["val"], device,
            args.seed, epochs, args.patience, args.learning_rate, args.max_seq_len,
            args.batch_profile, args.neutral_response_mode,
            batch_profile_root / args.dataset / f"{name.lower()}.json",
        )
        test_loader = make_loader(
            datasets["test"], shuffle=False, batch_sizes=tuple(run["batch_sizes"])
        )
        test = predict(model, test_loader, device)
        test["model"] = name
        test["seed"] = args.seed
        predictions.append(test)
        metrics.append(subgroup_metrics(test, name, args.seed))
        run["test_auc"] = auc(test)
        run["training_variant"] = args.training_variant
        run["neutral_response_mode"] = args.neutral_response_mode
        runs.append(run)
        model_output.mkdir(parents=True, exist_ok=True)
        test.to_csv(model_prediction_path, index=False)
        metrics[-1].to_csv(model_metric_path, index=False)
        model_metadata_path.write_text(
            json.dumps(run, ensure_ascii=False, indent=2)
        )
        torch.save({"state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    "model": name, "n_problems": n_problems, "max_seq_len": args.max_seq_len,
                    "seed": args.seed, "training_intervention": args.training_variant,
                    "neutral_response_mode": args.neutral_response_mode,
                    "sample_protocol": args.sample_protocol,
                    "source_commit": SOURCE_COMMIT,
                    "source_model_config": SOURCE_MODEL_CONFIGS[name],
                    "problem_mapping": problem_mapping},
                   checkpoint_dir / f"{name.lower()}_seed{args.seed}.pt")
        print(f"  val_auc={run['best_val_auc']:.4f} test_auc={run['test_auc']:.4f}")
        del model
    prediction_frame = pd.concat(predictions, ignore_index=True)
    metric_frame = pd.concat(metrics, ignore_index=True)
    prediction_frame.to_csv(output / "retrained_predictions.csv", index=False)
    metric_frame.to_csv(output / "retrained_metrics.csv", index=False)
    (output / "run_metadata.json").write_text(json.dumps(runs, ensure_ascii=False, indent=2))
    if not args.smoke and not args.skip_recovery:
        print(
            "Source-model run: legacy frozen-model recovery comparison is intentionally skipped; "
            "frozen interventions must be regenerated from the source-model checkpoints.",
            flush=True,
        )
    print({split: len(dataset) for split, dataset in datasets.items()})


if __name__ == "__main__":
    main()
