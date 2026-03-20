import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from numpy.fft import fft, ifft

from src import config
from src.data import prepare_train_dataframe
from src.utils import ensure_dirs, set_seed

sns.set_style("whitegrid")


def prove_seasonality(df):
    daily = df.groupby(config.DATE_COL)[config.TARGET_COL].sum().sort_index()
    series = daily.values - daily.values.mean()
    n = len(series)
    acf_full = np.real(ifft(np.abs(fft(series, 2 * n)) ** 2))[:n]
    acf_full /= acf_full[0]
    max_lag = 60

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(1, max_lag + 1), acf_full[1:max_lag + 1], width=0.7, color="steelblue")
    for lag in [7, 14, 21, 28]:
        ax.axvline(lag, color="red", linestyle="--", alpha=0.5, linewidth=0.8)
        ax.text(lag, acf_full[lag] + 0.02, f"lag={lag}", ha="center", fontsize=8, color="red")
    ax.set_xlabel("Лаг (дни)")
    ax.set_ylabel("Автокорреляция")
    ax.set_title("ACF агрегированных дневных продаж — пики на кратных 7 дням")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "acf_seasonality.png", dpi=150)
    plt.close(fig)
    print(f"  Saved → {config.FIGURES / 'acf_seasonality.png'}")
    print(f"  ACF(7)={acf_full[7]:.3f}  ACF(14)={acf_full[14]:.3f}  ACF(28)={acf_full[28]:.3f}")

    df_tmp = df.copy()
    df_tmp["dow"] = df_tmp[config.DATE_COL].dt.dayofweek
    dow_mean = df_tmp.groupby("dow")[config.TARGET_COL].mean()
    dow_labels = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(dow_labels, dow_mean.values, color=sns.color_palette("Set2", 7))
    ax.set_ylabel("Средние продажи")
    ax.set_title("Средние продажи по дню недели (весь датасет)")
    for i, v in enumerate(dow_mean.values):
        ax.text(i, v + 0.1, f"{v:.1f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "dow_seasonality.png", dpi=150)
    plt.close(fig)
    print(f"  Saved → {config.FIGURES / 'dow_seasonality.png'}")

    df_tmp["month"] = df_tmp[config.DATE_COL].dt.month
    month_mean = df_tmp.groupby("month")[config.TARGET_COL].mean()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(month_mean.index, month_mean.values, marker="o", linewidth=2, color="darkorange")
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Месяц")
    ax.set_ylabel("Средние продажи")
    ax.set_title("Средние продажи по месяцу")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "monthly_seasonality.png", dpi=150)
    plt.close(fig)
    print(f"  Saved → {config.FIGURES / 'monthly_seasonality.png'}")


def store_item_grouping(df):
    if "type" not in df.columns or "family" not in df.columns:
        print("  Columns 'type'/'family' not found, skipping heatmap")
        return

    top_families = df.groupby("family")[config.TARGET_COL].mean().nlargest(15).index
    pivot = df.groupby(["type", "family"])[config.TARGET_COL].mean().unstack(fill_value=0)
    pivot = pivot[pivot.columns.intersection(top_families)]

    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(pivot, ax=ax, cmap="YlOrRd", linewidths=0.3, fmt=".1f",
                annot=True, annot_kws={"size": 7})
    ax.set_title("Средние продажи: тип магазина × товарная категория (top-15)")
    ax.set_ylabel("Тип магазина")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "store_family_heatmap.png", dpi=150)
    plt.close(fig)
    print(f"  Saved → {config.FIGURES / 'store_family_heatmap.png'}")

    if "cluster" in df.columns:
        cluster_sales = df.groupby("cluster")[config.TARGET_COL].mean().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(cluster_sales.index.astype(str), cluster_sales.values, color="teal")
        ax.set_xlabel("Кластер магазина")
        ax.set_ylabel("Средние продажи")
        ax.set_title("Средние продажи по кластерам магазинов")
        fig.tight_layout()
        fig.savefig(config.FIGURES / "cluster_sales.png", dpi=150)
        plt.close(fig)
        print(f"  Saved → {config.FIGURES / 'cluster_sales.png'}")

    items_per_store = df.groupby("store_nbr")["item_nbr"].nunique().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(items_per_store.index.astype(str), items_per_store.values, color="slateblue")
    ax.set_xlabel("Магазин (store_nbr)")
    ax.set_ylabel("Уникальных товаров")
    ax.set_title("Количество уникальных товаров по магазинам")
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "items_per_store.png", dpi=150)
    plt.close(fig)
    print(f"  Saved → {config.FIGURES / 'items_per_store.png'}")


def main():
    set_seed()
    ensure_dirs()

    print("Загрузка данных …")
    df = prepare_train_dataframe(min_date=config.TRAIN_MIN_DATE)
    print(f"  {len(df):,} строк, {df.date.min().date()} — {df.date.max().date()}")

    print("\n=== Доказательство сезонности ===")
    prove_seasonality(df)

    print("\n=== Группировка магазинов по товарам ===")
    store_item_grouping(df)

    print("\nГотово.")


if __name__ == "__main__":
    main()
