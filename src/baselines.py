import numpy as np
import pandas as pd

from src import config
from src.metrics import nwrmsle, prepare_sample_weights
from src.validation import get_validation_folds, train_valid_split_by_dates


def naive_forecast(train_df: pd.DataFrame, valid_df: pd.DataFrame) -> np.ndarray:
    last_known = (
        train_df.groupby(config.ID_COLS)[config.TARGET_COL]
        .last()
        .rename("pred")
    )
    merged = valid_df[config.ID_COLS].merge(last_known, on=config.ID_COLS, how="left")
    return merged["pred"].fillna(0).values


def _fast_seasonal_naive(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    season_length: int = 7,
) -> np.ndarray:
    lookup = train_df.set_index(config.ID_COLS + [config.DATE_COL])[config.TARGET_COL].to_dict()
    naive = train_df.groupby(config.ID_COLS)[config.TARGET_COL].last().to_dict()

    keys = list(zip(
        valid_df["store_nbr"],
        valid_df["item_nbr"],
        valid_df[config.DATE_COL] - pd.Timedelta(days=season_length),
    ))
    naive_keys = list(zip(valid_df["store_nbr"], valid_df["item_nbr"]))

    return np.array([
        lookup.get(k, naive.get(nk, 0.0))
        for k, nk in zip(keys, naive_keys)
    ], dtype=np.float64)


def evaluate_baseline(
    forecast_fn,
    df: pd.DataFrame,
    model_name: str,
    fold_defs=None,
    **kwargs,
) -> pd.DataFrame:
    if fold_defs is None:
        fold_defs = get_validation_folds()

    rows = []
    for fold in fold_defs:
        train_df, valid_df = train_valid_split_by_dates(
            df, fold["valid_start"], fold["valid_end"]
        )
        if valid_df.empty:
            continue
        y_pred = forecast_fn(train_df, valid_df, **kwargs)
        y_true = valid_df[config.TARGET_COL].values
        weights = prepare_sample_weights(valid_df)
        score = nwrmsle(y_true, y_pred, weights)
        rows.append({
            "model": model_name,
            "fold_id": fold["fold_id"],
            "valid_start": str(fold["valid_start"].date()),
            "valid_end": str(fold["valid_end"].date()),
            "score": score,
        })
    return pd.DataFrame(rows)
