import matplotlib.pyplot as plt
import pandas as pd


def plot_stock_anomalies(
    df,
    stock_name,
    crash_only=True,
    event_windows=None,
    top_n_fallback=10,
):
    anomaly_column = f"{stock_name}_Crash_Anomaly" if crash_only else f"{stock_name}_Anomaly"
    anomaly_label = "Crash Anomaly" if crash_only else "Anomaly"

    plt.figure(figsize=(14, 6))
    ax = plt.gca()
    ax.plot(df["Date"], df[stock_name], label=stock_name)

    anomalies = df[df[anomaly_column] == 1]
    if crash_only and top_n_fallback:
        fallback = (
            df.nsmallest(top_n_fallback, f"{stock_name}_Drawdown")[["Date", stock_name]]
            .drop_duplicates(subset=["Date"])
        )
        fallback = fallback[~fallback["Date"].isin(anomalies["Date"])]
        anomalies = pd.concat([anomalies, fallback], ignore_index=True)
        anomalies = anomalies.sort_values("Date").drop_duplicates(subset=["Date"])

    ax.scatter(anomalies["Date"], anomalies[stock_name], color="red", label=anomaly_label)

    if event_windows is None:
        event_windows = []

    for event in event_windows:
        start = pd.to_datetime(event["start"])
        end = pd.to_datetime(event["end"])
        label = event["label"]
        color = event.get("color", "orange")

        ax.axvspan(start, end, color=color, alpha=0.12)

        window_df = df[(df["Date"] >= start) & (df["Date"] <= end)]
        if not window_df.empty:
            peak_idx = window_df[stock_name].idxmax()
            label_y = window_df.loc[peak_idx, stock_name]
        else:
            label_y = df[stock_name].max()

        ax.text(
            start,
            label_y,
            label,
            rotation=90,
            va="bottom",
            ha="left",
            fontsize=9,
            color=color,
        )

    title_suffix = "Crash-Focused Anomaly Detection" if crash_only else "Anomaly Detection"
    plt.title(f"{stock_name} Stock - {title_suffix}")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.show()
