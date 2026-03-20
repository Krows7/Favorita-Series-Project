from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
PREDICTIONS = RESULTS / "predictions"
SUBMISSIONS = RESULTS / "submissions"

SEED = 42
HORIZON = 16
TRAIN_MIN_DATE = "2017-01-01"

TARGET_COL = "unit_sales"
DATE_COL = "date"
ID_COLS = ["store_nbr", "item_nbr"]

VALIDATION_FOLDS = [
    ("2017-07-26", "2017-08-10"),
    ("2017-08-01", "2017-08-16"),
    ("2017-08-07", "2017-08-22"),
]

CATEGORICAL_COLS = [
    "store_nbr", "item_nbr", "family", "class",
    "city", "state", "type", "cluster", "perishable",
    "day_of_week", "month",
    "holiday_type", "holiday_locale",
]

CALENDAR_FEATURES = [
    "day_of_week", "day_of_month", "month",
    "week_of_year", "is_weekend", "is_month_start", "is_month_end",
]

LAG_FEATURES = ["lag_1", "lag_7", "lag_14", "lag_28"]

ROLLING_FEATURES = [
    "rolling_mean_7", "rolling_mean_14", "rolling_mean_28", "rolling_std_7",
]

PROMO_FEATURES = ["onpromotion", "promo_lag_1", "promo_lag_7"]

OIL_FEATURES = ["oil_price", "oil_rolling_mean_7"]

HOLIDAY_FEATURES = [
    "is_holiday", "is_event", "is_transferred",
    "holiday_type", "holiday_locale",
]

METADATA_FEATURES = [
    "family", "class", "perishable",
    "city", "state", "type", "cluster",
]

GROUP_MEAN_FEATURES = [
    "item_mean_sales", "store_mean_sales", "family_mean_sales",
]

BASE_FEATURES = (
    CALENDAR_FEATURES
    + METADATA_FEATURES
    + ["lag_7", "lag_14", "lag_28"]
    + ["horizon"]
)

FULL_FEATURES = (
    CALENDAR_FEATURES
    + METADATA_FEATURES
    + LAG_FEATURES
    + ROLLING_FEATURES
    + PROMO_FEATURES
    + OIL_FEATURES
    + HOLIDAY_FEATURES
    + GROUP_MEAN_FEATURES
    + ["horizon"]
)

LGBM_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 64,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "min_data_in_leaf": 100,
    "verbosity": -1,
    "seed": SEED,
}
