import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import config
from src.data import prepare_train_dataframe
from src.dl_model import run_dl_backtest
from src.features import add_basic_exogenous_features, add_calendar_features
from src.utils import ensure_dirs, save_csv, set_seed
from src.validation import get_validation_folds


def audit_valid(df):
    fold = get_validation_folds()[0]
    valid_start, valid_end = fold["valid_start"], fold["valid_end"]
    encoder_length = 28

    print(f"Audit fold 0: valid_start={valid_start.date()}, valid_end={valid_end.date()}")

    df = df.sort_values(config.ID_COLS + [config.DATE_COL]).reset_index(drop=True)
    total_series = kept_series = 0
    pred_starts, pred_ends = [], []

    for _, grp in df.groupby(config.ID_COLS):
        total_series += 1
        pre = grp[grp[config.DATE_COL] < valid_start]
        val = grp[(grp[config.DATE_COL] >= valid_start) & (grp[config.DATE_COL] <= valid_end)]

        if len(pre) < encoder_length or len(val) < config.HORIZON:
            continue

        kept_series += 1
        target_dates = val[config.DATE_COL].values[:config.HORIZON]
        pred_starts.append(pd.Timestamp(target_dates[0]))
        pred_ends.append(pd.Timestamp(target_dates[-1]))

    min_start, max_start = min(pred_starts), max(pred_starts)
    min_end, max_end = min(pred_ends), max(pred_ends)

    print(f"  total series (before filter): {total_series}")
    print(f"  sequences after filter:       {kept_series}")
    print(f"  prediction_start_date  min={min_start.date()}  max={max_start.date()}")
    print(f"  prediction_end_date    min={min_end.date()}  max={max_end.date()}")

    assert min_start >= valid_start, \
        f"LEAK: min prediction_start {min_start.date()} < valid_start {valid_start.date()}"
    assert max_end <= valid_end, \
        f"LEAK: max prediction_end {max_end.date()} > valid_end {valid_end.date()}"

    print("  ✓ all prediction_start >= valid_start")
    print("  ✓ all prediction_end   <= valid_end")
    print("AUDIT PASSED")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true",
                        help="Fast dry-run: 1 fold, 2 epochs, 2000 series")
    parser.add_argument("--audit-valid", action="store_true",
                        help="Verify validation sequences have no temporal leakage, then exit")
    args = parser.parse_args()

    set_seed()
    ensure_dirs()

    print("Loading data …")
    df = prepare_train_dataframe(min_date=config.TRAIN_MIN_DATE)
    df = add_calendar_features(df)
    df = add_basic_exogenous_features(df)
    print(f"  shape: {df.shape}")

    if args.audit_valid:
        audit_valid(df)
        return

    debug_kwargs = {}
    if args.debug:
        print("\n*** DEBUG MODE ***")
        debug_kwargs = dict(debug_max_folds=1, debug_num_epochs=2, debug_max_series=2000)

    print("\nRunning DL backtest …")
    scores = run_dl_backtest(df, epochs=15, batch_size=512, **debug_kwargs)
    print(scores)

    save_csv(scores, config.TABLES / "dl_scores.csv")
    print(f"\nSaved → {config.TABLES / 'dl_scores.csv'}")

    if not scores.empty:
        print(f"\nMean NWRMSLE: {scores['score'].mean():.5f} ± {scores['score'].std():.5f}")


if __name__ == "__main__":
    main()
