import numpy as np
import pandas as pd

from src import config


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df[config.DATE_COL]
    df["day_of_week"] = d.dt.dayofweek.astype(np.int8)
    df["day_of_month"] = d.dt.day.astype(np.int8)
    df["month"] = d.dt.month.astype(np.int8)
    df["week_of_year"] = d.dt.isocalendar().week.astype(np.int8)
    df["is_weekend"] = (d.dt.dayofweek >= 5).astype(np.int8)
    df["is_month_start"] = d.dt.is_month_start.astype(np.int8)
    df["is_month_end"] = d.dt.is_month_end.astype(np.int8)
    return df


def add_lag_features(
    df: pd.DataFrame,
    group_cols: list = None,
    lags: list = None,
) -> pd.DataFrame:
    if group_cols is None:
        group_cols = config.ID_COLS
    if lags is None:
        lags = [1, 7, 14, 28]
    df = df.sort_values(group_cols + [config.DATE_COL])
    grouped = df.groupby(group_cols)[config.TARGET_COL]
    for lag in lags:
        df[f"lag_{lag}"] = grouped.shift(lag)
    return df


def add_rolling_features(
    df: pd.DataFrame,
    group_cols: list = None,
    windows: list = None,
) -> pd.DataFrame:
    if group_cols is None:
        group_cols = config.ID_COLS
    if windows is None:
        windows = [7, 14, 28]
    df = df.sort_values(group_cols + [config.DATE_COL])
    grouped = df.groupby(group_cols)[config.TARGET_COL]
    for w in windows:
        df[f"rolling_mean_{w}"] = grouped.transform(
            lambda s: s.shift(1).rolling(w, min_periods=1).mean()
        )
    df["rolling_std_7"] = grouped.transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).std()
    )
    return df


def add_promo_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(config.ID_COLS + [config.DATE_COL])
    grouped = df.groupby(config.ID_COLS)["onpromotion"]
    df["promo_lag_1"] = grouped.shift(1).fillna(0).astype(np.int8)
    df["promo_lag_7"] = grouped.shift(7).fillna(0).astype(np.int8)
    return df


def add_basic_exogenous_features(df: pd.DataFrame) -> pd.DataFrame:
    if "oil_price" not in df.columns:
        return df
    df["oil_price"] = df["oil_price"].ffill().bfill()
    oil_daily = df.drop_duplicates(config.DATE_COL).set_index(config.DATE_COL)["oil_price"]
    oil_rm7 = oil_daily.rolling(7, min_periods=1).mean().rename("oil_rolling_mean_7")
    df = df.merge(oil_rm7.reset_index(), on=config.DATE_COL, how="left")
    return df


def add_group_mean_features(df: pd.DataFrame) -> pd.DataFrame:
    for col, name in [
        ("item_nbr", "item_mean_sales"),
        ("store_nbr", "store_mean_sales"),
        ("family", "family_mean_sales"),
    ]:
        df[name] = df.groupby(col)[config.TARGET_COL].transform("mean")
    return df


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    df = add_calendar_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_promo_features(df)
    df = add_basic_exogenous_features(df)
    df = add_group_mean_features(df)
    return df
