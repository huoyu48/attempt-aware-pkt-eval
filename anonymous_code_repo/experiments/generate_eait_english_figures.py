#!/usr/bin/env python3
"""Generate publication-ready English figures from the latest Sep 9 context_200 results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KT_ROOT = Path(".")
RESULTS_ROOT = KT_ROOT / "results/current/source_intervention_retraining/context_200"
LOSS_FILE = (
    KT_ROOT
    / "docs/reports/assets/attempt_aware_group_meeting_2026-07-28"
    / "source_history_contribution_decomposition_all_targets.csv"
)
CI_FILE = RESULTS_ROOT / "summary/source_specificity_student_bootstrap_all_targets.csv"
STRICT_CI_FILE = (
    RESULTS_ROOT / "summary/source_specificity_student_bootstrap_strict_equal_match.csv"
)
MIXTURE_FILE = RESULTS_ROOT / "overall_mixture_analysis_2026-09-06/overall_auc_mixture_sensitivity.csv"

OUT_DIR = Path("./figures_en")

DATASETS = ["bepkt", "codeworkout", "accoding"]
DATASET_LABELS = {
    "bepkt": "BePKT",
    "codeworkout": "CodeWorkout",
    "accoding": "ACcoding",
}
MODELS = ["DKT", "SAKT", "AKT", "SimpleKT"]
MODEL_COLORS = {
    "DKT": "#1f77b4",
    "SAKT": "#ff7f0e",
    "AKT": "#2ca02c",
    "SimpleKT": "#d62728",
}
MODEL_MARKERS = {
    "DKT": "o",
    "SAKT": "^",
    "AKT": "s",
    "SimpleKT": "D",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
        }
    )


def add_common_axes(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color="#e5e7eb", linewidth=0.7)
    ax.set_axisbelow(True)


def plot_mixture_sensitivity() -> None:
    df = pd.read_csv(MIXTURE_FILE)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), sharey=False)
    for ax, dataset in zip(axes, DATASETS):
        sub = df[df["dataset"] == dataset]
        for model in MODELS:
            m = sub[sub["model"] == model].sort_values("retry_share")
            x = 100 * m["retry_share"].to_numpy()
            y = m["auc"].to_numpy()
            ax.plot(
                x,
                y,
                marker=MODEL_MARKERS[model],
                color=MODEL_COLORS[model],
                linewidth=1.8,
                markersize=5.5,
                label=model,
            )
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_xlabel("Retry evaluation weight (%)")
        ax.set_xticks([20, 40, 50, 60, 80])
        add_common_axes(ax)
    axes[0].set_ylabel("Weighted Overall AUC")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.05),
        frameon=False,
    )
    fig.suptitle(
        "Overall AUC shifts by 2.40–5.22 pp under fixed predictions as Retry weight varies",
        y=1.01,
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "figure_1_overall_auc_mixture_sensitivity_en.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def prepare_loss_and_ci() -> tuple[pd.DataFrame, pd.DataFrame]:
    loss = pd.read_csv(LOSS_FILE)
    loss["same_neutralized_auc"] = loss["retry_control_auc"] - loss["same_history_auc_loss"]
    loss["different_neutralized_auc"] = (
        loss["retry_control_auc"] - loss["matched_different_history_auc_loss"]
    )
    loss["extra_pp"] = 100 * loss["same_history_extra_contribution_auc"]

    ci = pd.read_csv(CI_FILE)
    ci["extra_low_pp"] = -100 * ci["specificity_auc_ci_high"]
    ci["extra_high_pp"] = -100 * ci["specificity_auc_ci_low"]
    return loss, ci


def plot_neutralized_auc(loss: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), sharex=True, sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        frame = loss[loss["dataset"] == dataset].set_index("model").loc[MODELS].reset_index()
        y = np.arange(len(MODELS))[::-1]
        for row_y, (_, row) in zip(y, frame.iterrows()):
            same = row["same_neutralized_auc"]
            different = row["different_neutralized_auc"]
            ax.plot([same, different], [row_y, row_y], color="#9ca3af", linewidth=1.5, zorder=1)
            ax.scatter(same, row_y, s=54, color="#d55e00", marker="o", zorder=2)
            ax.scatter(different, row_y, s=54, color="#0072b2", marker="s", zorder=2)
            label_y = row_y - 0.30 if row_y == y.max() else row_y + 0.30
            ax.text(same - 0.001, label_y, f"{same:.3f}", ha="right", va="center", fontsize=8, color="#a44400")
            ax.text(different + 0.001, label_y, f"{different:.3f}", ha="left", va="center", fontsize=8, color="#005b8c")
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_yticks(y, MODELS)
        ax.set_xlim(0.62, 0.75)
        ax.set_xticks(np.arange(0.62, 0.751, 0.02))
        ax.set_xlabel("Retry AUC")
        add_common_axes(ax)
    fig.suptitle(
        "Retry AUC under same-problem vs. matched different-problem neutralization",
        y=1.02,
        fontsize=13,
        fontweight="bold",
    )
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#d55e00", label="Same-problem neutralized", markersize=8),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#0072b2", label="Matched different-problem neutralized", markersize=8),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure_2_neutralized_retry_auc_en.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_loss_decomposition(loss: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), sharex=True, sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        frame = loss[loss["dataset"] == dataset].set_index("model").loc[MODELS].reset_index()
        y = np.arange(len(MODELS))[::-1]
        same_loss = 100 * frame["same_history_auc_loss"].to_numpy()
        different_loss = 100 * frame["matched_different_history_auc_loss"].to_numpy()
        ax.barh(y + 0.17, same_loss, height=0.30, color="#d55e00")
        ax.barh(y - 0.17, different_loss, height=0.30, color="#0072b2")
        for row_y, a, b in zip(y, same_loss, different_loss):
            ax.text(a + 0.08, row_y + 0.17, f"{a:.2f}", va="center", fontsize=8, color="#a44400")
            ax.text(
                b + (0.08 if b >= 0 else -0.08),
                row_y - 0.17,
                f"{b:.2f}",
                va="center",
                ha="left" if b >= 0 else "right",
                fontsize=8,
                color="#005b8c",
            )
        ax.axvline(0, color="#6b7280", linewidth=1)
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_yticks(y, MODELS)
        ax.set_xlim(-1.2, 6.8)
        ax.set_xlabel("AUC loss relative to Control (pp)")
        add_common_axes(ax)
    fig.suptitle(
        "AUC loss relative to Control: same-problem neutralization causes greater degradation",
        y=1.02,
        fontsize=13,
        fontweight="bold",
    )
    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#d55e00", label="Loss after same-problem neutralization"),
        plt.Rectangle((0, 0), 1, 1, color="#0072b2", label="Loss after matched different-problem neutralization"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure_3_auc_loss_decomposition_en.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_extra_contribution(loss: pd.DataFrame, ci: pd.DataFrame) -> None:
    merged = loss.merge(
        ci[["dataset", "model", "extra_low_pp", "extra_high_pp"]],
        on=["dataset", "model"],
        how="inner",
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), sharex=True, sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        frame = merged[merged["dataset"] == dataset].set_index("model").loc[MODELS].reset_index()
        y = np.arange(len(MODELS))[::-1]
        for row_y, (_, row) in zip(y, frame.iterrows()):
            effect, low, high = row[["extra_pp", "extra_low_pp", "extra_high_pp"]]
            ax.hlines(row_y, low, high, color="#0072b2", linewidth=2)
            ax.scatter(effect, row_y, s=55, color="#0072b2", zorder=3)
            ax.text(high + 0.16, row_y, f"{effect:.2f} [{low:.2f}, {high:.2f}]", va="center", fontsize=7.8, color="#004d77")
        ax.axvline(0, color="#6b7280", linewidth=1)
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_yticks(y, MODELS)
        ax.set_xlim(-1.5, 9.6)
        ax.set_xlabel("E_same (AUC pp, 95% CI)")
        add_common_axes(ax)
    fig.suptitle(
        "Same-problem extra contribution E_same: 12/12 positive, 9/12 CIs exclude zero",
        y=0.98,
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.02,
        "E_same = AUC(Matched-different-neutralized) - AUC(Same-neutralized); error bars show 2,000-replicate student-level 95% CIs.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.02, 0.08, 0.98, 0.90))
    fig.savefig(OUT_DIR / "figure_4_same_history_extra_contribution_ci_en.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_strict_extra_contribution() -> None:
    ci = pd.read_csv(STRICT_CI_FILE)
    ci["extra_pp"] = -100 * ci["specificity_auc"]
    ci["extra_low_pp"] = -100 * ci["specificity_auc_ci_high"]
    ci["extra_high_pp"] = -100 * ci["specificity_auc_ci_low"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), sharex=True, sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        frame = ci[ci["dataset"] == dataset].set_index("model").loc[MODELS].reset_index()
        y = np.arange(len(MODELS))[::-1]
        for row_y, (_, row) in zip(y, frame.iterrows()):
            effect, low, high = row[["extra_pp", "extra_low_pp", "extra_high_pp"]]
            ax.hlines(row_y, low, high, color="#0072b2", linewidth=2)
            ax.scatter(effect, row_y, s=55, color="#0072b2", zorder=3)
            ax.text(high + 0.16, row_y, f"{effect:.2f} [{low:.2f}, {high:.2f}]", va="center", fontsize=7.8, color="#004d77")
        ax.axvline(0, color="#6b7280", linewidth=1)
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_yticks(y, MODELS)
        ax.set_xlim(-1.5, 9.6)
        ax.set_xlabel("Strict E_same (AUC pp, 95% CI)")
        add_common_axes(ax)
    fig.suptitle(
        "Same-problem extra contribution under strict one-to-one count-matched retraining",
        y=0.98,
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.02,
        "Retrained on targets where available different-problem history >= k_t; 12/12 positive, 9/12 CIs exclude zero.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.02, 0.08, 0.98, 0.90))
    fig.savefig(OUT_DIR / "figure_5_strict_equal_match_extra_contribution_ci_en.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    plot_mixture_sensitivity()
    loss, ci = prepare_loss_and_ci()
    plot_neutralized_auc(loss)
    plot_loss_decomposition(loss)
    plot_extra_contribution(loss, ci)
    plot_strict_extra_contribution()
    print(f"Wrote 5 English figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
