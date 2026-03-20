import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.data import prepare_train_dataframe
from src.features import build_feature_table
from src.lgbm_model import run_lgbm_backtest
from src.utils import ensure_dirs, save_csv, set_seed


def main():
    set_seed()
    ensure_dirs()

    print("Loading and building features …")
    df = prepare_train_dataframe(min_date=config.TRAIN_MIN_DATE)
    df = build_feature_table(df)
    print(f"  shape: {df.shape}")

    base_cols = [c for c in config.BASE_FEATURES if c in df.columns]
    print(f"\n{'='*60}\n[lgbm_base] features: {len(base_cols)}\n{'='*60}")
    base_scores, _ = run_lgbm_backtest(df, base_cols)
    base_scores["model"] = "lgbm_base"
    print(base_scores)

    full_cols = [c for c in config.FULL_FEATURES if c in df.columns]
    print(f"\n{'='*60}\n[lgbm_full] features: {len(full_cols)}\n{'='*60}")
    full_scores, model = run_lgbm_backtest(df, full_cols)
    full_scores["model"] = "lgbm_full"
    print(full_scores)

    all_scores = pd.concat([base_scores, full_scores], ignore_index=True)
    save_csv(all_scores, config.TABLES / "lgbm_scores.csv")
    print(f"\nSaved scores → {config.TABLES / 'lgbm_scores.csv'}")

    imp = pd.DataFrame({
        "feature": model.feature_name(),
        "importance": model.feature_importance("gain"),
    }).sort_values("importance", ascending=False)

    fig, ax = plt.subplots(figsize=(8, max(4, len(imp) * 0.3)))
    ax.barh(imp["feature"], imp["importance"])
    ax.set_xlabel("Gain")
    ax.set_title("LightGBM feature importance (full)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(config.FIGURES / "feature_importance.png", dpi=150)
    plt.close(fig)
    print(f"Saved importance → {config.FIGURES / 'feature_importance.png'}")

    summary = all_scores.groupby("model")["score"].agg(mean_score="mean", std_score="std").reset_index()
    print("\n=== Summary ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
