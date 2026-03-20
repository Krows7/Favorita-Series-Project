import os
import random
from pathlib import Path

import numpy as np
import torch

from src import config


def set_seed(seed: int = config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dirs():
    for d in [
        config.DATA_PROCESSED,
        config.TABLES,
        config.FIGURES,
        config.PREDICTIONS,
        config.SUBMISSIONS,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def save_csv(df, path, **kwargs):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, **kwargs)


def reduce_memory_usage(df):
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object and str(col_type) != "category":
            c_min, c_max = df[col].min(), df[col].max()
            if str(col_type).startswith("int"):
                for dt in [np.int8, np.int16, np.int32, np.int64]:
                    if c_min >= np.iinfo(dt).min and c_max <= np.iinfo(dt).max:
                        df[col] = df[col].astype(dt)
                        break
            else:
                for dt in [np.float32, np.float64]:
                    if c_min >= np.finfo(dt).min and c_max <= np.finfo(dt).max:
                        df[col] = df[col].astype(dt)
                        break
    return df
