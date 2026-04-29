import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def build_stock_feature_table(histories):
    rows = []

    for stock_name, df in histories.items():
        rows.append(
            {
                "Stock": stock_name,
                "Mean_Return": df[f"{stock_name}_Return"].mean(),
                "Mean_5D_Return": df[f"{stock_name}_Return_5D"].mean(),
                "Mean_20D_Return": df[f"{stock_name}_Return_20D"].mean(),
                "Mean_Volatility": df[f"{stock_name}_Volatility"].mean(),
                "Worst_Drawdown": df[f"{stock_name}_Drawdown"].min(),
                "Crash_Days": df[f"{stock_name}_Crash_Anomaly"].sum(),
            }
        )

    return pd.DataFrame(rows)


def run_kmeans_clustering(feature_df, n_clusters=2):
    feature_columns = [
        "Mean_Return",
        "Mean_5D_Return",
        "Mean_20D_Return",
        "Mean_Volatility",
        "Worst_Drawdown",
        "Crash_Days",
    ]

    X = feature_df[feature_columns]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    feature_df = feature_df.copy()
    feature_df["Cluster"] = model.fit_predict(X_scaled)
    feature_df.attrs["scaled_features"] = X_scaled.tolist()

    print("\nK-Means Clustering of Stocks:\n")
    print(feature_df[["Stock", "Cluster"] + feature_columns].to_string(index=False))

    plt.figure(figsize=(8, 6))
    plt.scatter(
        feature_df["Mean_Volatility"],
        feature_df["Worst_Drawdown"],
        c=feature_df["Cluster"],
        cmap="viridis",
        s=180,
    )

    for _, row in feature_df.iterrows():
        plt.text(
            row["Mean_Volatility"],
            row["Worst_Drawdown"],
            f" {row['Stock']} (C{row['Cluster']})",
            fontsize=9,
        )

    plt.title("K-Means Stock Clusters")
    plt.xlabel("Average Volatility")
    plt.ylabel("Worst Drawdown")
    plt.show()

    return feature_df
