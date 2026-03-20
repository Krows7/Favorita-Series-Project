import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import config
from src.data import prepare_train_dataframe
from src.features import build_feature_table
from src.lgbm_model import run_lgbm_backtest
from src.utils import ensure_dirs, save_csv, set_seed

ABLATIONS = {
    "full": [],
    "without_promo": config.PROMO_FEATURES,
    "without_holidays": config.HOLIDAY_FEATURES,
    "without_oil": config.OIL_FEATURES,
}


def main():
    set_seed()
    ensure_dirs()

    print("Loading and building features …")
    df = prepare_train_dataframe(min_date=config.TRAIN_MIN_DATE)
    df = build_feature_table(df)

    full_cols = [c for c in config.FULL_FEATURES if c in df.columns]

    all_rows = []
    for name, drop_feats in ABLATIONS.items():
        cols = [c for c in full_cols if c not in drop_feats]
        print(f"\n{'='*60}\n[{name}] features: {len(cols)}\n{'='*60}")
        scores, _ = run_lgbm_backtest(df, cols)
        scores["model"] = name
        all_rows.append(scores)
        print(scores)

    results = pd.concat(all_rows, ignore_index=True)
    save_csv(results, config.TABLES / "ablation.csv")
    print(f"\nSaved → {config.TABLES / 'ablation.csv'}")

    summary = results.groupby("model")["score"].agg(mean_score="mean", std_score="std").reset_index()
    print("\n=== Summary ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
