import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.analysis import (
    make_results_table,
    plot_ablation,
    plot_model_comparison,
    plot_segment_errors,
    segment_error_analysis,
)
from src.data import prepare_train_dataframe
from src.features import build_feature_table
from src.lgbm_model import run_lgbm_backtest
from src.metrics import inverse_target_transform
from src.utils import ensure_dirs, save_csv, set_seed
from src.validation import get_validation_folds, train_valid_split_by_dates


def main():
    set_seed()
    ensure_dirs()

    print("Building final results table …")
    summary = make_results_table()
    save_csv(summary, config.TABLES / "final_results.csv")
    print(summary.to_string(index=False))

    print("\nPlotting model comparison …")
    plot_model_comparison(summary)

    print("Plotting ablation …")
    plot_ablation()

    print("\nRunning segment error analysis (lgbm_full, fold 0) …")
    df = prepare_train_dataframe(min_date=config.TRAIN_MIN_DATE)
    df = build_feature_table(df)

    fold = get_validation_folds()[0]
    full_cols = [c for c in config.FULL_FEATURES if c in df.columns]
    _, model = run_lgbm_backtest(df, full_cols, fold_defs=[fold])

    train_df, valid_df = train_valid_split_by_dates(df, fold["valid_start"], fold["valid_end"])
    vdf = valid_df.copy()
    vdf["horizon"] = (vdf[config.DATE_COL] - train_df[config.DATE_COL].max()).dt.days.clip(1, config.HORIZON)

    cols_needed = [c for c in full_cols if c in vdf.columns]
    if "horizon" not in cols_needed:
        cols_needed.append("horizon")

    X_val = vdf[cols_needed].copy()
    for c in config.CATEGORICAL_COLS:
        if c in X_val.columns:
            X_val[c] = X_val[c].astype("category")

    seg = segment_error_analysis(vdf, inverse_target_transform(model.predict(X_val)))
    print(seg.to_string(index=False))

    print("\nPlotting segment errors …")
    plot_segment_errors(seg)

    print("\nDone.")


if __name__ == "__main__":
    main()
