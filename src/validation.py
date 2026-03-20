import pandas as pd

from src import config
from src.metrics import nwrmsle, prepare_sample_weights


def get_validation_folds():
    return [
        {"fold_id": i, "valid_start": pd.Timestamp(vs), "valid_end": pd.Timestamp(ve)}
        for i, (vs, ve) in enumerate(config.VALIDATION_FOLDS)
    ]


def train_valid_split_by_dates(df, valid_start, valid_end):
    train = df[df[config.DATE_COL] < valid_start]
    valid = df[
        (df[config.DATE_COL] >= valid_start) & (df[config.DATE_COL] <= valid_end)
    ]
    return train, valid


def evaluate_on_folds(model_runner, df, fold_defs=None):
    if fold_defs is None:
        fold_defs = get_validation_folds()

    rows = []
    for fold in fold_defs:
        train_df, valid_df = train_valid_split_by_dates(
            df, fold["valid_start"], fold["valid_end"]
        )
        if valid_df.empty:
            continue
        y_pred = model_runner(train_df, valid_df)
        y_true = valid_df[config.TARGET_COL].values
        weights = prepare_sample_weights(valid_df)
        score = nwrmsle(y_true, y_pred, weights)
        rows.append({
            "fold_id": fold["fold_id"],
            "valid_start": str(fold["valid_start"].date()),
            "valid_end": str(fold["valid_end"].date()),
            "score": score,
        })

    return pd.DataFrame(rows)


def summarize_scores(scores: pd.DataFrame, model_name: str = "") -> pd.DataFrame:
    return pd.DataFrame([{
        "model": model_name,
        "mean_score": scores["score"].mean(),
        "std_score": scores["score"].std(),
    }])
