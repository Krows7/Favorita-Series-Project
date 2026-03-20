import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import config
from src.baselines import _fast_seasonal_naive, evaluate_baseline, naive_forecast
from src.data import prepare_train_dataframe
from src.utils import ensure_dirs, set_seed


def main():
    set_seed()
    ensure_dirs()

    print("Loading train data …")
    df = prepare_train_dataframe(min_date=config.TRAIN_MIN_DATE)
    print(f"  rows: {len(df):,}  date range: {df.date.min().date()} — {df.date.max().date()}")

    naive_scores = evaluate_baseline(naive_forecast, df, model_name="Naive")
    print("\n[Naive]")
    print(naive_scores.to_string(index=False))

    sn_scores = evaluate_baseline(_fast_seasonal_naive, df, model_name="SeasonalNaive")
    print("\n[SeasonalNaive]")
    print(sn_scores.to_string(index=False))

    all_scores = pd.concat([naive_scores, sn_scores], ignore_index=True)
    all_scores.to_csv(config.TABLES / "baselines.csv", index=False)
    print(f"\nSaved → {config.TABLES / 'baselines.csv'}")

    summary = all_scores.groupby("model")["score"].agg(mean_score="mean", std_score="std").reset_index()
    print("\n=== Summary ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
