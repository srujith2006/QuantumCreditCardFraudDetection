from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(y_true, probabilities, threshold: float = 0.5) -> dict:
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    result = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true, predictions, labels=[0, 1], target_names=["legitimate", "fraud"], zero_division=0, output_dict=True
        ),
    }
    result["roc_auc"] = (
        float(roc_auc_score(y_true, probabilities)) if len(np.unique(y_true)) == 2 else None
    )
    return result


def choose_validation_thresholds(y_true, probabilities) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5, 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    high = float(thresholds[int(np.nanargmax(f1))])
    eligible = np.flatnonzero(recall[:-1] >= 0.90)
    medium = (
        float(thresholds[eligible[np.argmax(precision[eligible])]])
        if len(eligible)
        else high
    )
    return min(medium, high), high


def save_evaluation(name: str, y_true, probabilities, threshold: float, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(y_true, probabilities, threshold)
    metrics["model"] = name
    (output_dir / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    fig, axis = plt.subplots()
    axis.imshow(matrix, cmap="Blues")
    axis.set(title=f"{name} confusion matrix", xlabel="Predicted", ylabel="Actual")
    for (row, column), value in np.ndenumerate(matrix):
        axis.text(column, row, str(value), ha="center", va="center")
    fig.savefig(output_dir / f"{name}_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, probabilities)
        prec, rec, _ = precision_recall_curve(y_true, probabilities)
        (output_dir / f"{name}_curves.json").write_text(
            json.dumps(
                {
                    "roc": [{"fpr": float(x), "tpr": float(y)} for x, y in zip(fpr, tpr)],
                    "precision_recall": [
                        {"recall": float(x), "precision": float(y)} for x, y in zip(rec, prec)
                    ],
                }
            ),
            encoding="utf-8",
        )
        for curve_name, x, y, xlabel, ylabel in (
            ("roc", fpr, tpr, "False positive rate", "True positive rate"),
            ("precision_recall", rec, prec, "Recall", "Precision"),
        ):
            fig, axis = plt.subplots()
            axis.plot(x, y)
            axis.set(title=f"{name} {curve_name.replace('_', ' ')}", xlabel=xlabel, ylabel=ylabel)
            fig.savefig(output_dir / f"{name}_{curve_name}.png", bbox_inches="tight")
            plt.close(fig)
    return metrics


def save_comparison(
    metrics: list[dict], output_dir: Path, basename: str = "model_comparison"
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {key: value for key, value in entry.items() if key not in {"confusion_matrix", "classification_report"}}
            for entry in metrics
        ]
    ).to_csv(output_dir / f"{basename}.csv", index=False)
    (output_dir / f"{basename}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
