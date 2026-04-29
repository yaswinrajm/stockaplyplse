from features.anomaly_detection import plot_stock_anomalies
from features.clustering_analysis import build_stock_feature_table, run_kmeans_clustering
from features.correlation_analysis import normalize_prices, run_correlation_analysis
from features.evaluation import (
    evaluate_anomaly_detection,
    evaluate_clustering,
    write_report_summary,
)
from features.market_anomaly import run_market_wide_anomaly_detection
from features.sector_comparison import plot_sector_comparison
from features.stock_data import load_stock_data, load_stock_histories


def main():
    selected_stocks = ["RELIANCE", "TCS", "WIPRO"]
    histories = load_stock_histories()
    df = load_stock_data(stock_names=selected_stocks)
    reliance_events = [
        {
            "label": "2008 Global Crash",
            "start": "2008-01-01",
            "end": "2009-03-31",
            "color": "darkred",
        },
        {
            "label": "2017 Correction",
            "start": "2017-08-01",
            "end": "2017-10-31",
            "color": "darkorange",
        },
        {
            "label": "2020 COVID Crash",
            "start": "2020-02-01",
            "end": "2020-05-31",
            "color": "purple",
        },
    ]

    stock_columns = selected_stocks
    anomaly_columns = [
        "RELIANCE_Crash_Anomaly",
        "TCS_Crash_Anomaly",
        "WIPRO_Crash_Anomaly",
    ]

    plot_stock_anomalies(
        histories["RELIANCE"],
        "RELIANCE",
        crash_only=True,
        event_windows=reliance_events,
    )

    df_norm = normalize_prices(df, stock_columns)
    run_correlation_analysis(df_norm)

    df = run_market_wide_anomaly_detection(df, anomaly_columns, threshold=2)

    plot_sector_comparison(
        df_norm,
        {
            "RELIANCE": "Reliance (Oil)",
            "TCS": "TCS (IT)",
            "WIPRO": "WIPRO (IT)",
        },
    )

    stock_feature_df = build_stock_feature_table(histories)
    clustered_features = run_kmeans_clustering(stock_feature_df, n_clusters=2)
    anomaly_results = evaluate_anomaly_detection(histories, selected_stocks, reliance_events)
    clustering_score = evaluate_clustering(clustered_features)
    write_report_summary(anomaly_results, clustering_score)

    return df


if __name__ == "__main__":
    main()
