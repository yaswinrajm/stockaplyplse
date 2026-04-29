import matplotlib.pyplot as plt


def plot_sector_comparison(df_norm, label_map):
    plt.figure(figsize=(12, 6))

    for stock_name, label in label_map.items():
        plt.plot(df_norm.index, df_norm[stock_name], label=label)

    plt.title("Sector Comparison (Normalized Prices)")
    plt.xlabel("Date")
    plt.ylabel("Relative Growth")
    plt.legend()
    plt.show()
