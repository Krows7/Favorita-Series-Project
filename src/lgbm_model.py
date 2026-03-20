import gc

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config
from src.metrics import (
    inverse_target_transform,
    nwrmsle,
    prepare_sample_weights,
    target_transform,
)
from src.validation import get_validation_folds, train_valid_split_by_dates

MAX_TRAIN_DAYS = 75


def _build_horizon_rows(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    max_train_days: int = MAX_TRAIN_DAYS,
):
    id_cols = config.ID_COLS
    date_col = config.DATE_COL

    if max_train_days is not None:
        cutoff = df[date_col].max() - pd.Timedelta(days=max_train_days + config.HORIZON)
        df = df.loc[df[date_col] >= cutoff]

    df = df.sort_values(id_cols + [date_col]).reset_index(drop=True)

    rng = np.random.RandomState(config.SEED)
    keep_frac = 1.0 / config.HORIZON
    grouped_target = df.groupby(id_cols)[target_col]

    parts = []
    for h in range(1, config.HORIZON + 1):
        shifted = grouped_target.shift(-h)
        valid_mask = shifted.notna()
        sample_mask = pd.Series(rng.random(len(df)) < keep_frac, index=df.index)
        mask = valid_mask & sample_mask

        chunk = df.loc[mask].copy()
        chunk["horizon"] = np.int8(h)
        chunk["_target_h"] = shifted[mask].values
        parts.append(chunk)
        del shifted, valid_mask, sample_mask, mask

    out = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    return out


def prepare_lgbm_dataset(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str = config.TARGET_COL,
    max_train_days: int = MAX_TRAIN_DAYS,
):
    expanded = _build_horizon_rows(df, feature_cols, target_col, max_train_days)
    y = target_transform(expanded["_target_h"].values)

    cols_needed = [c for c in feature_cols if c in expanded.columns]
    if "horizon" not in cols_needed:
        cols_needed.append("horizon")

    X = expanded[cols_needed].copy()
    for c in config.CATEGORICAL_COLS:
        if c in X.columns:
            X[c] = X[c].astype("category")

    weights = prepare_sample_weights(expanded)
    del expanded
    gc.collect()
    return X, y, weights


def train_lgbm(
    X_train, y_train, w_train,
    X_valid=None, y_valid=None, w_valid=None,
    params: dict = None,
    num_rounds: int = 800,
    early_stopping: int = 50,
    categorical_cols: list = None,
):
    if params is None:
        params = config.LGBM_PARAMS.copy()

    cat_cols = categorical_cols or [c for c in config.CATEGORICAL_COLS if c in X_train.columns]
    dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train,
                         categorical_feature=cat_cols, free_raw_data=False)

    callbacks = [lgb.log_evaluation(100)]
    valid_sets = [dtrain]
    valid_names = ["train"]

    if X_valid is not None:
        dvalid = lgb.Dataset(X_valid, label=y_valid, weight=w_valid,
                             categorical_feature=cat_cols, free_raw_data=False)
        valid_sets.append(dvalid)
        valid_names.append("valid")
        callbacks.append(lgb.early_stopping(early_stopping))

    return lgb.train(
        params, dtrain,
        num_boost_round=num_rounds,
        valid_sets=valid_sets,
        valid_names=valid_names,
        callbacks=callbacks,
    )


def _predict_fold(model, valid_df, feature_cols):
    last_train_date = valid_df[config.DATE_COL].min() - pd.Timedelta(days=1)
    df = valid_df.copy()
    df["horizon"] = (df[config.DATE_COL] - last_train_date).dt.days.clip(1, config.HORIZON)

    cols_needed = [c for c in feature_cols if c in df.columns]
    if "horizon" not in cols_needed:
        cols_needed.append("horizon")

    X = df[cols_needed].copy()
    for c in config.CATEGORICAL_COLS:
        if c in X.columns:
            X[c] = X[c].astype("category")

    return inverse_target_transform(model.predict(X))


def run_lgbm_backtest(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str = config.TARGET_COL,
    fold_defs=None,
    params: dict = None,
    num_rounds: int = 800,
    max_train_days: int = MAX_TRAIN_DAYS,
):
    if fold_defs is None:
        fold_defs = get_validation_folds()

    rows = []
    model = None
    for fold in fold_defs:
        print(f"\n--- Fold {fold['fold_id']}: {fold['valid_start'].date()} → {fold['valid_end'].date()} ---")

        train_df, valid_df = train_valid_split_by_dates(
            df, fold["valid_start"], fold["valid_end"]
        )

        X_train, y_train, w_train = prepare_lgbm_dataset(
            train_df, feature_cols, target_col, max_train_days
        )
        model = train_lgbm(X_train, y_train, w_train, params=params, num_rounds=num_rounds)

        last_train_date = train_df[config.DATE_COL].max()
        vdf = valid_df.copy()
        vdf["horizon"] = (vdf[config.DATE_COL] - last_train_date).dt.days.clip(1, config.HORIZON)

        cols_needed = [c for c in feature_cols if c in vdf.columns]
        if "horizon" not in cols_needed:
            cols_needed.append("horizon")

        X_val = vdf[cols_needed].copy()
        for c in config.CATEGORICAL_COLS:
            if c in X_val.columns:
                X_val[c] = X_val[c].astype("category")

        y_pred = inverse_target_transform(model.predict(X_val))
        score = nwrmsle(vdf[target_col].values, y_pred, prepare_sample_weights(vdf))

        print(f"  NWRMSLE = {score:.5f}")
        rows.append({
            "fold_id": fold["fold_id"],
            "valid_start": str(fold["valid_start"].date()),
            "valid_end": str(fold["valid_end"].date()),
            "score": score,
        })

    return pd.DataFrame(rows), model


def fit_full_and_predict_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list,
    target_col: str = config.TARGET_COL,
    params: dict = None,
    num_rounds: int = 800,
    max_train_days: int = MAX_TRAIN_DAYS,
):
    X_train, y_train, w_train = prepare_lgbm_dataset(
        train_df, feature_cols, target_col, max_train_days
    )
    model = train_lgbm(X_train, y_train, w_train, params=params, num_rounds=num_rounds)

    last_train_date = train_df[config.DATE_COL].max()
    tdf = test_df.copy()
    tdf["horizon"] = (tdf[config.DATE_COL] - last_train_date).dt.days.clip(1, config.HORIZON)

    cols_needed = [c for c in feature_cols if c in tdf.columns]
    if "horizon" not in cols_needed:
        cols_needed.append("horizon")

    X_test = tdf[cols_needed].copy()
    for c in config.CATEGORICAL_COLS:
        if c in X_test.columns:
            X_test[c] = X_test[c].astype("category")

    return inverse_target_transform(model.predict(X_test)), model
