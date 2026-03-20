import numpy as np


def target_transform(y):
    return np.log1p(np.clip(y, 0, None))


def inverse_target_transform(y_log):
    return np.clip(np.expm1(y_log), 0, None)


def prepare_sample_weights(df, perishable_col="perishable"):
    return np.where(df[perishable_col] == 1, 1.25, 1.0)


def nwrmsle(y_true, y_pred, weights):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    y_pred = np.clip(y_pred, 0, None)

    log_diff = np.log1p(y_true) - np.log1p(y_pred)
    score = np.sqrt(np.sum(weights * log_diff ** 2) / np.sum(weights))
    return score
