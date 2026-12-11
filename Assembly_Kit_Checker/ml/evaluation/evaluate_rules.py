
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def evaluate_rules(y_true, y_pred):

    results = {}

    results["Accuracy"] = accuracy_score(
        y_true, y_pred
    )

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

    actual_results = [0, 1, 0, 1, 1, 0, 0, 1]

    predicted_results = [0, 1, 0, 1, 0, 0, 1, 1]

    results = evaluate_rules(
        actual_results,
        predicted_results
    )

    print("\nASSEMBLY RULE EVALUATION")
    print("-----------------------")

    for metric, value in results.items():
        print(metric, ":", value)
