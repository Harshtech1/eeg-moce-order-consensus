"""Render submission figures from the two audited EAV runs."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = ROOT / "reports/audit/controlled_5fps_full_v1_monitor"
FIGURES = HERE / "figures"
RUNS = ROOT / "experiments/eav_reproduction"
RUN_NAMES = ["released_code_baseline_v1", "controlled_5fps_full_v1"]
LABELS = ["Original rate", "5 fps"]
COLORS = ["#22577A", "#B25321"]
EMOTIONS = ["Neutral", "Anger", "Calmness", "Sadness", "Happiness"]
METRICS = {"balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro-F1"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def read(path):
    return json.loads(path.read_text())


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def read_run(name):
    summaries, rows = [], {}
    for i in range(10):
        directory = RUNS / name / f"fold_{i:02}"
        receipt = read(directory / "complete.json")
        attempt = directory / receipt["attempt"]
        for filename in ("predictions.csv", "summary.json"):
            path = attempt / filename
            assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["sha256"][filename]
        summaries.append(read(attempt / "summary.json"))
        with (attempt / "predictions.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = (int(row["subject"]), int(row["trial_id"]))
                assert key not in rows and int(row["fold"]) == i
                rows[key] = tuple(int(row[field]) for field in (
                    "y_true", "y_pred_pre_adaptation", "y_pred", "fold"))
    assert len(rows) == 4200 and len({s for s, _ in rows}) == 42
    return summaries, rows


def plot_metrics(summary):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.65), layout="constrained", sharey=True)
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for i, (name, label, color) in enumerate(zip(("original", "fps5"), LABELS, COLORS)):
            stats = [summary[name][phase][metric] for phase in ("pre", "post")]
            val = np.array([r["mean"] for r in stats]) * 100
            sd = np.array([r["sample_sd"] for r in stats]) * 100
            x = np.arange(2) + (i - .5) * .32
            ax.bar(x, val, width=.30, yerr=sd, capsize=4, color=color, label=label)
            for xx, yy in zip(x, val):
                ax.text(xx, yy - 5, f"{yy:.1f}", ha="center", va="center",
                        color="white", fontsize=9, fontweight="bold")
        ax.set(title=title, xticks=[0, 1], xticklabels=["Before adaptation", "After adaptation"], ylim=(0, 100))
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Subject mean ± sample SD (%)")
    axes[1].legend(loc="upper left", frameon=False)
    save(fig, "adaptation_metrics.png")


def plot_deltas(rows):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.55), layout="constrained", sharey=True)
    for ax, (metric, title) in zip(axes, METRICS.items()):
        delta = np.sort([100 * float(r["delta"]) for r in rows
                         if r["phase"] == "post" and r["metric"] == metric])
        assert len(delta) == 42
        ax.axhline(0, color="#64748B", linewidth=1)
        ax.scatter(np.arange(1, 43), delta, c=np.where(delta < 0, COLORS[0], COLORS[1]), s=18)
        ax.axhline(delta.mean(), color="#222222", linestyle="--", linewidth=1,
                   label=f"Mean {delta.mean():+.2f} pp")
        ax.set(title=title, xlabel="Subjects ranked by change")
        ax.legend(loc="upper left", frameon=False)
    axes[0].set_ylabel("5 fps minus original rate (pp)")
    save(fig, "paired_subject_deltas.png")


def plot_training(summaries):
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.5), layout="constrained", sharex=True)
    for i, (run, label, color) in enumerate(zip(summaries, LABELS, COLORS)):
        x = np.arange(10) + (i - .5) * .35
        axes[0].bar(x, [r["epochs_completed"] for r in run], width=.33, color=color, label=label)
        axes[0].scatter(x, [r["checkpoint"]["best_epoch"] + 1 for r in run],
                        marker="_", s=100, linewidths=1.5, color="white")
        axes[1].bar(x, [r["total_seconds"] / 60 for r in run], width=.33, color=color)
    axes[0].set_ylabel("Epochs completed")
    axes[0].set_ylim(0, 115)
    axes[0].legend(loc="upper left", ncols=2, frameon=False)
    axes[1].set(ylabel="Runtime (min)", xlabel="Outer fold", xticks=range(10))
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    save(fig, "training_by_fold.png")


def plot_confusion(predictions):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained", sharey=True)
    for ax, label, rows in zip(axes, LABELS, predictions):
        matrix = np.zeros((5, 5), dtype=int)
        for actual, _, predicted, _ in rows.values():
            matrix[actual, predicted] += 1
        assert (matrix.sum(axis=1) == 840).all()
        percent = matrix / 840 * 100
        im = ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
        for y in range(5):
            for x in range(5):
                ax.text(x, y, f"{percent[y, x]:.1f}", ha="center", va="center",
                        color="white" if percent[y, x] >= 55 else "#0B2540")
        ax.set(title=label, xlabel="Predicted emotion", xticks=range(5),
               xticklabels=EMOTIONS, yticks=range(5), yticklabels=EMOTIONS)
        ax.tick_params(axis="x", labelrotation=35)
    axes[0].set_ylabel("True emotion")
    fig.colorbar(im, ax=axes, shrink=.85, label="Share of true class (%)")
    save(fig, "post_adaptation_confusion.png")


def plot_workflow():
    fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
    ax.set(xlim=(0, 10), ylim=(0, 3.2))
    ax.axis("off")
    boxes = [
        (1.2, 2.2, "1. Align EAV", "42 subjects\n4,200 speaking trials"),
        (3.7, 2.2, "2. Prepare inputs", "Shared EEG and audio\nOriginal-rate or 5 fps AUs"),
        (6.2, 2.2, "3. Fit EEG-MoCE", "Ten subject-grouped folds\nSelect by validation loss"),
        (8.7, 2.2, "4. Evaluate", "Predict before and after\nunlabeled adaptation"),
    ]
    for x, y, heading, body in boxes:
        ax.add_patch(plt.Rectangle((x - 1.07, y - .62), 2.14, 1.24,
                                   facecolor="#EDF4F8", edgecolor=COLORS[0], linewidth=1.2))
        ax.text(x, y + .29, heading, ha="center", va="center",
                color=COLORS[0], fontweight="bold")
        ax.text(x, y - .16, body, ha="center", va="center", linespacing=1.4)
    for (left, y, *_), (right, *_) in zip(boxes, boxes[1:]):
        ax.annotate("", (right - 1.10, y), (left + 1.10, y),
                    arrowprops=dict(arrowstyle="->", color="#64748B", linewidth=1.2))
    ax.text(5, .62, "Independent audit  |  Match trial keys, verify checkpoints, recompute metrics",
            ha="center", va="center", color="#26394B",
            bbox=dict(boxstyle="round,pad=.55", facecolor="#F4F6F8", edgecolor="#CFD8E0"))
    save(fig, "reproduction_workflow.png")


def plot_validation(summaries):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.55), sharey=True, layout="constrained")
    for ax, run, label, color in zip(axes, summaries, LABELS, COLORS):
        first = run[0]
        val = {row["epoch"] + 1: row["val_loss"] for row in first["epoch_records"] if "val_loss" in row}
        train = {row["epoch"] + 1: row["trn_loss"] for row in first["epoch_records"] if "trn_loss" in row}
        assert len(val) == len(train) == first["epochs_completed"]
        best = first["checkpoint"]["best_epoch"] + 1
        assert val[best] == min(val.values())
        ax.plot(list(train), list(train.values()), color="#8294A5", alpha=.65, label="Training")
        ax.plot(list(val), list(val.values()), color=color, label="Validation")
        ax.scatter(best, val[best], color=color, edgecolor="white", zorder=3,
                   label=f"Selected epoch {best}")
        ax.set(title=label, xlabel="Epoch")
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Cross-entropy loss")
    save(fig, "validation_fold0.png")


def plot_fold_scores(predictions):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained", sharey=True)
    for rows, label, color in zip(predictions, LABELS, COLORS):
        values = []
        for fold in range(10):
            matrix = np.zeros((5, 5), dtype=int)
            for truth, _, prediction, index in rows.values():
                if index == fold:
                    matrix[truth, prediction] += 1
            diagonal = matrix.diagonal()
            values.append([np.mean(diagonal / matrix.sum(axis=1)),
                           np.mean(2 * diagonal / (matrix.sum(axis=0) + matrix.sum(axis=1)))])
        for ax, points in zip(axes, np.asarray(values).T):
            ax.plot(range(10), points * 100, marker="o", markersize=4, color=color, label=label)
    for ax, metric in zip(axes, METRICS.values()):
        ax.set(title=metric, xlabel="Outer fold", xticks=range(10), ylim=(55, 92))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Post-adaptation fold score (%)")
    axes[1].legend(loc="lower right", frameon=False)
    save(fig, "post_adaptation_fold_scores.png")


def main():
    FIGURES.mkdir(exist_ok=True)
    summaries, predictions = zip(*(read_run(name) for name in RUN_NAMES))
    assert {k: (v[0], v[3]) for k, v in predictions[0].items()} == {
        k: (v[0], v[3]) for k, v in predictions[1].items()}
    summary = read(AUDIT / "paired_summary.json")
    assert summary["unique_trials"] == 4200 and summary["subjects"] == 42
    with (AUDIT / "paired_subject_metrics.csv").open(newline="") as stream:
        paired = list(csv.DictReader(stream))
    assert len(paired) == 42 * 2 * 2
    for metric in METRICS:
        for phase in ("pre", "post"):
            group = [row for row in paired if row["metric"] == metric and row["phase"] == phase]
            assert len({row["subject"] for row in group}) == 42
            for name, col in (("original", "original_rate"), ("fps5", "fps5")):
                values = [float(row[col]) for row in group]
                assert abs(np.mean(values) - summary[name][phase][metric]["mean"]) < 1e-12
                assert abs(np.std(values, ddof=1) - summary[name][phase][metric]["sample_sd"]) < 1e-12
    plot_metrics(summary)
    plot_deltas(paired)
    plot_training(summaries)
    plot_confusion(predictions)
    plot_workflow()
    plot_validation(summaries)
    plot_fold_scores(predictions)
    print(f"Matplotlib {matplotlib.__version__}: validated trials and metrics, wrote seven figures")


if __name__ == "__main__":
    main()
