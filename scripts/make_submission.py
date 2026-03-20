import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import load_raw_data, prepare_test_dataframe, prepare_train_dataframe
from src.features import (
    add_basic_exogenous_features,
    add_calendar_features,
    add_group_mean_features,
    add_promo_features,
    build_feature_table,
)
from src.lgbm_model import fit_full_and_predict_test
from src.utils import ensure_dirs, save_csv, set_seed

SUBMISSION_FEATURES = (
    config.CALENDAR_FEATURES
    + config.METADATA_FEATURES
    + config.PROMO_FEATURES
    + config.OIL_FEATURES
    + config.HOLIDAY_FEATURES
    + config.GROUP_MEAN_FEATURES
    + ["horizon"]
)


def _build_test_features(train_df, test_df):
    test_df = add_calendar_features(test_df)
    test_df = add_promo_features(test_df)
    test_df = add_basic_exogenous_features(test_df)
    for col, name in [
        ("item_nbr", "item_mean_sales"),
        ("store_nbr", "store_mean_sales"),
        ("family", "family_mean_sales"),
    ]:
        means = train_df.groupby(col)[config.TARGET_COL].mean().rename(name)
        test_df = test_df.merge(means, on=col, how="left")
        test_df[name] = test_df[name].fillna(0)
    return test_df


def main():
    set_seed()
    ensure_dirs()

    print("Loading train data …")
    train_df = prepare_train_dataframe(min_date=config.TRAIN_MIN_DATE)
    train_df = build_feature_table(train_df)

    print("Loading test data …")
    test_df = _build_test_features(train_df, prepare_test_dataframe())

    feature_cols = [c for c in SUBMISSION_FEATURES if c in train_df.columns and c in test_df.columns]
    print(f"Using {len(feature_cols)} features for submission")

    print("Training final model on full train …")
    y_pred, _ = fit_full_and_predict_test(train_df, test_df, feature_cols)

    sub = load_raw_data()["sample_sub"].copy()
    sub["unit_sales"] = y_pred
    out = config.SUBMISSIONS / "submission_lgbm.csv"
    save_csv(sub, out)
    print(f"Saved submission → {out}  ({len(sub)} rows)")


if __name__ == "__main__":
    main()
