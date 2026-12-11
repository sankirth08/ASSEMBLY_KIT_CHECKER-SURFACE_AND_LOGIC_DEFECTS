
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def evaluate_anomaly(y_true, y_scores, threshold=0.5):

    y_pred = (y_scores >= threshold).astype(int)

    results = {}

    if len(np.unique(y_true)) == 2:
        results["Image AUROC"] = roc_auc_score(y_true, y_scores)
    else:
        results["Image AUROC"] = "Not available: only one class"

    results["Precision"] = precision_score(
        y_true, y_pred, zero_division=0
    )

    results["Recall"] = recall_score(
        y_true, y_pred, zero_division=0
    )

    results["F1 Score"] = f1_score(
        y_true, y_pred, zero_division=0
    )

    results["Confusion Matrix"] = confusion_matrix(
        y_true, y_pred
    )

    return results


if __name__ == "__main__":

    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])

    y_scores = np.array([
        0.10, 0.20, 0.90, 0.85,
        0.30, 0.75, 0.15, 0.95
    ])

    results = evaluate_anomaly(
        y_true,
        y_scores,
        threshold=0.5
    )

    print("\nANOMALY DETECTION EVALUATION")
    print("----------------------------")

    for metric, value in results.items():
        print(metric, ":", value)
