import matplotlib.pyplot as plt


def normalize_prices(df, stock_columns):
    normalized = df.set_index("Date")[stock_columns]
    return normalized / normalized.iloc[0]


def run_correlation_analysis(df_norm):
    corr = df_norm.corr()

    print("\nCorrelation Matrix:\n")
    print(corr)

    plt.figure(figsize=(6, 5))
    plt.imshow(corr, cmap="coolwarm", interpolation="none")
    plt.colorbar()

    plt.xticks(range(len(corr.columns)), corr.columns)
    plt.yticks(range(len(corr.columns)), corr.columns)

    plt.title("Stock Correlation Heatmap")
    plt.show()

    return corr
