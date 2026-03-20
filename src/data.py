import pandas as pd
import numpy as np

from src import config


def load_raw_data():
    raw = config.DATA_RAW
    data = {
        "train": pd.read_csv(raw / "train.csv", dtype={"onpromotion": str}),
        "test": pd.read_csv(raw / "test.csv", dtype={"onpromotion": str}),
        "items": pd.read_csv(raw / "items.csv"),
        "stores": pd.read_csv(raw / "stores.csv"),
        "oil": pd.read_csv(raw / "oil.csv"),
        "holidays": pd.read_csv(raw / "holidays_events.csv"),
        "transactions": pd.read_csv(raw / "transactions.csv"),
        "sample_sub": pd.read_csv(raw / "sample_submission.csv"),
    }
    for key in ["train", "test", "oil", "holidays", "transactions"]:
        data[key]["date"] = pd.to_datetime(data[key]["date"])
    return data


def _process_oil(oil: pd.DataFrame) -> pd.DataFrame:
    price_col = [c for c in oil.columns if c.lower() != "date"][0]
    oil = oil.rename(columns={price_col: "oil_price"})
    date_min, date_max = oil["date"].min(), oil["date"].max()
    oil = oil.set_index("date").reindex(pd.date_range(date_min, date_max, freq="D"))
    oil.index.name = "date"
    oil["oil_price"] = oil["oil_price"].interpolate(method="linear").ffill().bfill()
    return oil.reset_index()


def _process_holidays(holidays: pd.DataFrame) -> pd.DataFrame:
    holidays = holidays.copy()
    holidays["is_holiday"] = (holidays["type"] != "Work Day").astype(np.int8)
    holidays["is_event"] = (holidays["type"] == "Event").astype(np.int8)
    holidays["is_transferred"] = holidays["transferred"].fillna(False).astype(np.int8)
    holidays = holidays.rename(columns={"type": "holiday_type", "locale": "holiday_locale"})
    priority = {"National": 0, "Regional": 1, "Local": 2}
    holidays["_prio"] = holidays["holiday_locale"].map(priority).fillna(3)
    holidays = holidays.sort_values("_prio").drop_duplicates(subset=["date"], keep="first")
    holidays = holidays.drop(columns=["_prio", "description", "locale_name", "transferred"])
    return holidays


def merge_metadata(df, items, stores, oil, holidays, transactions=None):
    df = df.merge(items, on="item_nbr", how="left")
    df = df.merge(stores, on="store_nbr", how="left")
    df = df.merge(oil, on="date", how="left")
    df = df.merge(
        holidays[["date", "is_holiday", "is_event", "is_transferred",
                   "holiday_type", "holiday_locale"]],
        on="date", how="left",
    )
    for col in ["is_holiday", "is_event", "is_transferred"]:
        df[col] = df[col].fillna(0).astype(np.int8)
    for col in ["holiday_type", "holiday_locale"]:
        df[col] = df[col].fillna("None")
    if transactions is not None:
        df = df.merge(transactions, on=["date", "store_nbr"], how="left")
    return df


def _clean_promo(df):
    df["onpromotion"] = (
        df["onpromotion"]
        .map({"True": 1, "False": 0, "1": 1, "0": 0})
        .fillna(0)
        .astype(np.int8)
    )
    return df


def prepare_train_dataframe(min_date=None):
    data = load_raw_data()
    train = data["train"]
    if min_date is not None:
        train = train[train["date"] >= pd.Timestamp(min_date)].copy()
    else:
        train = train.copy()
    train[config.TARGET_COL] = train[config.TARGET_COL].clip(lower=0)
    train = _clean_promo(train)
    oil = _process_oil(data["oil"])
    holidays = _process_holidays(data["holidays"])
    return merge_metadata(train, data["items"], data["stores"], oil, holidays)


def prepare_test_dataframe():
    data = load_raw_data()
    test = _clean_promo(data["test"].copy())
    oil = _process_oil(data["oil"])
    holidays = _process_holidays(data["holidays"])
    return merge_metadata(test, data["items"], data["stores"], oil, holidays)
