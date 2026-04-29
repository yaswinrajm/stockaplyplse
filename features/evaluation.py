from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics import silhouette_score

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)


def _build_event_label(df, event_windows):
    event_label = pd.Series(0, index=df.index, dtype="int64")

    for event in event_windows:
        start = pd.to_datetime(event["start"])
        end = pd.to_datetime(event["end"])
        event_label |= ((df["Date"] >= start) & (df["Date"] <= end)).astype("int64")

    return event_label


def evaluate_anomaly_detection(histories, stock_names, event_windows):
    rows = []

    for stock_name in stock_names:
        df = histories[stock_name].copy()
        y_true = _build_event_label(df, event_windows)
        y_pred = df[f"{stock_name}_Crash_Anomaly"].astype("int64")

        rows.append(
            {
                "Stock": stock_name,
                "Accuracy": accuracy_score(y_true, y_pred),
                "Precision": precision_score(y_true, y_pred, zero_division=0),
                "Recall": recall_score(y_true, y_pred, zero_division=0),
                "F1": f1_score(y_true, y_pred, zero_division=0),
                "Labeled_Event_Days": int(y_true.sum()),
                "Predicted_Anomaly_Days": int(y_pred.sum()),
            }
        )

    results = pd.DataFrame(rows)

    print("\nAnomaly Detection Metrics (weak labels from event windows):\n")
    print(results.to_string(index=False))
    results.to_csv(REPORTS_DIR / "anomaly_metrics.csv", index=False)

    return results


def write_report_summary(anomaly_results, clustering_score):
    lines = [
        "Anomaly Detector Report Summary",
        "==============================",
        "",
        "This project uses weak labels based on known market event windows.",
        "That means the anomaly metrics are useful for comparison and demonstration,",
        "but they are not the same as metrics from manually labeled ground-truth data.",
        "",
        "Anomaly Detection Metrics:",
    ]

    for _, row in anomaly_results.iterrows():
        lines.extend(
            [
                (
                    f"- {row['Stock']}: Accuracy={row['Accuracy']:.4f}, "
                    f"Precision={row['Precision']:.4f}, Recall={row['Recall']:.4f}, "
                    f"F1={row['F1']:.4f}"
                ),
                (
                    f"  Labeled event days={int(row['Labeled_Event_Days'])}, "
                    f"Predicted anomaly days={int(row['Predicted_Anomaly_Days'])}"
                ),
            ]
        )

    lines.extend(
        [
            "",
            "Clustering Metric:",
            (
                f"- Silhouette Score={clustering_score:.4f}"
                if clustering_score is not None
                else "- Silhouette Score could not be computed."
            ),
            "",
            "Interpretation Guide:",
            "- Accuracy shows the overall fraction of correctly classified days.",
            "- Precision shows how many predicted anomaly days matched labeled event days.",
            "- Recall shows how many labeled event days were successfully detected.",
            "- F1 balances precision and recall into one score.",
            "- Silhouette Score measures how well-separated the K-Means clusters are.",
        ]
    )

    (REPORTS_DIR / "summary.txt").write_text("\n".join(lines), encoding="utf-8")


def evaluate_clustering(feature_df):
    if "Cluster" not in feature_df.columns or len(feature_df) < 3:
        print("\nClustering Metrics:\nNot enough data to compute silhouette score.")
        return None

    if feature_df["Cluster"].nunique() < 2:
        print("\nClustering Metrics:\nOnly one cluster found; silhouette score unavailable.")
        return None

    X = feature_df.attrs.get("scaled_features")
    if X is None:
        print("\nClustering Metrics:\nScaled feature matrix not available for silhouette score.")
        return None

    score = silhouette_score(X, feature_df["Cluster"])
    print(f"\nClustering Metrics:\nSilhouette Score: {score:.4f}")
    feature_df.to_csv(REPORTS_DIR / "clustering_assignments.csv", index=False)
    pd.DataFrame([{"Silhouette_Score": score}]).to_csv(
        REPORTS_DIR / "clustering_metrics.csv",
        index=False,
    )
    return score
