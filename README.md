# Stock Market Anomaly Detector

This project analyzes historical stock price data to detect unusual market behavior, compare stock relationships, and group stocks with similar characteristics.

It combines:
- anomaly detection using `IsolationForest`
- crash-focused rule-based filtering
- correlation analysis
- market-wide anomaly detection
- sector comparison with normalized prices
- K-Means clustering
- evaluation metrics and report exports

## Features

### 1. Anomaly Detection
The project detects unusual behavior in stock price movements using engineered features such as:
- daily return
- 5-day return
- 20-day return
- rolling volatility
- volume z-score
- drawdown

It also highlights known crisis periods such as:
- 2008 Global Crash
- 2017 correction window
- 2020 COVID crash

### 2. Correlation Analysis
The project normalizes stock prices and computes a correlation matrix to compare how selected stocks move relative to one another.

### 3. Market-Wide Anomaly Detection
It identifies dates where two or more selected stocks show crash anomalies at the same time.

### 4. Sector Comparison
The project plots normalized stock prices together so relative growth can be compared visually.

### 5. K-Means Clustering
The project clusters stocks using summary behavior metrics such as:
- average returns
- average volatility
- worst drawdown
- number of crash days

### 6. Evaluation Metrics
The project exports:
- `Accuracy`
- `Precision`
- `Recall`
- `F1 Score`
- `Silhouette Score`

Note:
The anomaly detection metrics use weak labels based on known market event windows, not manually labeled ground-truth anomaly data.

## Project Structure

```text
anamoly_detector/
|-- data/
|   |-- ADANIPORTS.csv
|   |-- AXISBANK.csv
|   |-- BPCL.csv
|   |-- ONGC.csv
|   |-- POWERGRID.csv
|   |-- RELIANCE.csv
|   |-- SUNPHARMA.csv
|   |-- TATAMOTORS.csv
|   |-- TCS.csv
|   `-- WIPRO.csv
|-- features/
|   |-- anomaly_detection.py
|   |-- clustering_analysis.py
|   |-- correlation_analysis.py
|   |-- evaluation.py
|   |-- market_anomaly.py
|   |-- sector_comparison.py
|   |-- stock_data.py
|   `-- __init__.py
|-- reports/
|-- main.py
|-- requirements.txt
`-- README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/stock-market-anomaly-detector.git
cd stock-market-anomaly-detector
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
py -m pip install -r requirements.txt
```

## Usage

Run the project with:

```powershell
py main.py
```

The script will:
- plot crash-focused anomaly detection for `RELIANCE`
- display the correlation heatmap
- show market-wide anomalies across selected stocks
- show normalized sector comparison
- run K-Means clustering across all available stock CSVs
- print evaluation metrics in the terminal
- export report files to the `reports/` folder

## Output Files

After running the project, these files are generated inside `reports/`:

- `anomaly_metrics.csv`
- `clustering_assignments.csv`
- `clustering_metrics.csv`
- `summary.txt`

## Methodology

### Anomaly Detection
`IsolationForest` is used on engineered market features. A hybrid crash rule is then applied to emphasize downside events such as sustained selloffs and large drawdowns.

### Correlation
Selected stock prices are normalized and compared using a Pearson correlation matrix.

### Clustering
`KMeans` groups stocks based on long-term behavior statistics, helping identify which stocks behave similarly across the dataset.

### Evaluation
The anomaly detector is evaluated using event-window labels. This provides a practical benchmark for a project setting, though it should be described as weak-label evaluation rather than strict supervised evaluation.

## Tech Stack

- Python
- pandas
- matplotlib
- scikit-learn

## Future Improvements

- add more labeled market event windows
- tune clustering with elbow method
- add sector-specific clustering
- export plots automatically
- build a Streamlit dashboard

## Author

Created as a stock market anomaly detection and clustering project using historical Indian stock market data.
