from pathlib import Path

import pandas as pd
from sklearn.ensemble import IsolationForest

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_SELECTED_STOCKS = ["RELIANCE", "TCS", "WIPRO"]


def process_stock(file_name, stock_name, contamination=0.03):
    df = pd.read_csv(DATA_DIR / file_name)
    df.columns = df.columns.str.strip()

    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="coerce")
    df["Open"] = pd.to_numeric(df["Open"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")

    df = df.dropna(subset=["Open", "Close", "Volume"])

    df["Return"] = (df["Close"] - df["Open"]) / df["Open"]
    df["Return_5D"] = df["Close"].pct_change(periods=5)
    df["Return_20D"] = df["Close"].pct_change(periods=20)
    df["Volatility"] = df["Close"].pct_change().rolling(window=10).std()
    df["Volume_Z"] = (
        (df["Volume"] - df["Volume"].rolling(window=20).mean())
        / df["Volume"].rolling(window=20).std()
    )
    df["Rolling_Max_252"] = df["Close"].rolling(window=252, min_periods=60).max()
    df["Drawdown"] = (df["Close"] / df["Rolling_Max_252"]) - 1
    feature_columns = ["Return", "Return_5D", "Return_20D", "Volatility", "Volume_Z", "Drawdown"]
    df = df.replace([float("inf"), float("-inf")], pd.NA)
    df = df.dropna(subset=feature_columns).copy()

    if df.empty:
        raise ValueError(
            f"No usable feature rows after preprocessing for {stock_name} ({file_name})."
        )

    model = IsolationForest(contamination=contamination, random_state=42)
    df["Anomaly"] = model.fit_predict(df[feature_columns])
    df["Anomaly"] = df["Anomaly"].map({1: 0, -1: 1})

    # Hybrid crash rule:
    # 1. model-based downside shocks
    # 2. direct regime detection for deep drawdowns / sustained selloffs
    df["Crash_Anomaly"] = (
        (
            (df["Anomaly"] == 1)
            & (
                (df["Return"] < -0.025)
                | (df["Return_5D"] < -0.06)
                | (df["Drawdown"] < -0.12)
            )
        )
        | (df["Return_20D"] < -0.12)
        | (df["Drawdown"] < -0.22)
    ).astype(int)

    return df[
        [
            "Date",
            "Close",
            "Anomaly",
            "Crash_Anomaly",
            "Return",
            "Return_5D",
            "Return_20D",
            "Volatility",
            "Drawdown",
        ]
    ].rename(
        columns={
            "Close": stock_name,
            "Anomaly": f"{stock_name}_Anomaly",
            "Crash_Anomaly": f"{stock_name}_Crash_Anomaly",
            "Return": f"{stock_name}_Return",
            "Return_5D": f"{stock_name}_Return_5D",
            "Return_20D": f"{stock_name}_Return_20D",
            "Volatility": f"{stock_name}_Volatility",
            "Drawdown": f"{stock_name}_Drawdown",
        }
    )


def _display_name_from_file(file_name):
    return Path(file_name).stem.upper()


def load_stock_histories(stock_files=None):
    if stock_files is None:
        stock_files = sorted(DATA_DIR.glob("*.csv"))

    histories = {}
    for file_path in stock_files:
        file_name = file_path.name if hasattr(file_path, "name") else str(file_path)
        stock_name = _display_name_from_file(file_name)
        try:
            histories[stock_name] = process_stock(file_name, stock_name)
        except ValueError as exc:
            if stock_name in DEFAULT_SELECTED_STOCKS:
                raise
            print(f"Skipping {stock_name}: {exc}")

    return histories


def load_stock_data(stock_names=None):
    histories = load_stock_histories()
    if stock_names is None:
        stock_names = DEFAULT_SELECTED_STOCKS

    base_stock = stock_names[0]
    df = (
        histories[base_stock][
            ["Date", base_stock, f"{base_stock}_Anomaly", f"{base_stock}_Crash_Anomaly"]
        ].copy()
    )

    for stock_name in stock_names[1:]:
        df = df.merge(
            histories[stock_name][
                ["Date", stock_name, f"{stock_name}_Anomaly", f"{stock_name}_Crash_Anomaly"]
            ],
            on="Date",
        )

    return df.dropna()
