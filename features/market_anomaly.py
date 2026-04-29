def run_market_wide_anomaly_detection(df, anomaly_columns, threshold=2):
    df = df.copy()
    df["Market_Anomaly"] = df[anomaly_columns].sum(axis=1)

    print(f"\nMarket-Wide Anomalies ({threshold} or more stocks):\n")
    print(df[df["Market_Anomaly"] >= threshold][["Date", "Market_Anomaly"]])

    return df
