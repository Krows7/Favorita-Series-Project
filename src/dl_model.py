import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src import config
from src.metrics import nwrmsle
from src.validation import get_validation_folds, train_valid_split_by_dates

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DL_FEATURE_COLS = [
    config.TARGET_COL, "onpromotion", "day_of_week", "month", "oil_price",
]


class TimeSeriesDataset(Dataset):
    def __init__(self, sequences, targets, weights):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.weights = torch.tensor(weights, dtype=torch.float32)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx], self.weights[idx]


def build_sequences(
    df: pd.DataFrame,
    feature_cols: list = None,
    target_col: str = config.TARGET_COL,
    encoder_length: int = 28,
    horizon: int = config.HORIZON,
):
    if feature_cols is None:
        feature_cols = DL_FEATURE_COLS

    available = [c for c in feature_cols if c in df.columns]
    df = df.sort_values(config.ID_COLS + [config.DATE_COL]).reset_index(drop=True)

    sequences, targets, weights_list = [], [], []

    for _, grp in df.groupby(config.ID_COLS):
        vals = grp[available].values.astype(np.float32)
        sales = grp[target_col].values.astype(np.float64)
        perishable = grp["perishable"].iloc[0] if "perishable" in grp.columns else 0
        w = 1.25 if perishable == 1 else 1.0

        sales_idx = available.index(target_col) if target_col in available else None
        if sales_idx is not None:
            vals[:, sales_idx] = np.log1p(np.clip(vals[:, sales_idx], 0, None))

        n = len(vals)
        for i in range(n - encoder_length - horizon + 1):
            seq = vals[i: i + encoder_length]
            tgt = np.log1p(np.clip(sales[i + encoder_length: i + encoder_length + horizon], 0, None))
            if len(tgt) == horizon:
                sequences.append(seq)
                targets.append(tgt)
                weights_list.append(w)

    sequences = np.nan_to_num(np.array(sequences, dtype=np.float32), 0.0)
    targets = np.nan_to_num(np.array(targets, dtype=np.float32), 0.0)
    weights_arr = np.array(weights_list, dtype=np.float32)

    return TimeSeriesDataset(sequences, targets, weights_arr)


def build_validation_sequences(
    df: pd.DataFrame,
    valid_start: pd.Timestamp,
    valid_end: pd.Timestamp,
    feature_cols: list = None,
    target_col: str = config.TARGET_COL,
    encoder_length: int = 28,
    horizon: int = config.HORIZON,
):
    """One (encoder, target) pair per series anchored at the forecast origin.

    Encoder: last *encoder_length* rows strictly before *valid_start*.
    Target: first *horizon* rows in [valid_start, valid_end].
    """
    if feature_cols is None:
        feature_cols = DL_FEATURE_COLS

    available = [c for c in feature_cols if c in df.columns]
    df = df.sort_values(config.ID_COLS + [config.DATE_COL]).reset_index(drop=True)

    sequences, targets, weights_list = [], [], []

    for _, grp in df.groupby(config.ID_COLS):
        pre = grp[grp[config.DATE_COL] < valid_start]
        val = grp[(grp[config.DATE_COL] >= valid_start) & (grp[config.DATE_COL] <= valid_end)]

        if len(pre) < encoder_length or len(val) < horizon:
            continue

        encoder_rows = pre.iloc[-encoder_length:]
        vals = encoder_rows[available].values.astype(np.float32)

        sales_idx = available.index(target_col) if target_col in available else None
        if sales_idx is not None:
            vals[:, sales_idx] = np.log1p(np.clip(vals[:, sales_idx], 0, None))

        tgt = np.log1p(np.clip(val[target_col].values[:horizon].astype(np.float64), 0, None))
        perishable = grp["perishable"].iloc[0] if "perishable" in grp.columns else 0

        sequences.append(vals)
        targets.append(tgt)
        weights_list.append(1.25 if perishable == 1 else 1.0)

    sequences = np.nan_to_num(np.array(sequences, dtype=np.float32), 0.0)
    targets = np.nan_to_num(np.array(targets, dtype=np.float32), 0.0)
    weights_arr = np.array(weights_list, dtype=np.float32)

    return TimeSeriesDataset(sequences, targets, weights_arr)


class GRUForecaster(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, horizon: int = config.HORIZON):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h.squeeze(0))


def _eval_loss(model, dataset, criterion, batch_size):
    if len(dataset) == 0:
        return float("nan")
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total = 0.0
    with torch.no_grad():
        for seq, tgt, _ in loader:
            seq, tgt = seq.to(DEVICE), tgt.to(DEVICE)
            total += criterion(model(seq), tgt).item() * seq.size(0)
    return total / len(dataset)


def train_dl_model(
    train_dataset: TimeSeriesDataset,
    valid_dataset: TimeSeriesDataset = None,
    input_size: int = None,
    hidden_size: int = 64,
    lr: float = 1e-3,
    epochs: int = 15,
    batch_size: int = 512,
):
    if input_size is None:
        input_size = train_dataset.sequences.shape[-1]

    model = GRUForecaster(input_size, hidden_size).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for seq, tgt, _ in train_loader:
            seq, tgt = seq.to(DEVICE), tgt.to(DEVICE)
            pred = model(seq)
            loss = criterion(pred, tgt)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * seq.size(0)
        msg = f"  epoch {epoch+1:02d}/{epochs}  train_loss={total_loss / len(train_dataset):.4f}"
        if valid_dataset is not None:
            msg += f"  val_loss={_eval_loss(model, valid_dataset, criterion, batch_size):.4f}"
        print(msg)

    return model


def predict_dl_model(model, dataset: TimeSeriesDataset, batch_size: int = 1024):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds = []
    with torch.no_grad():
        for seq, _, _ in loader:
            preds.append(model(seq.to(DEVICE)).cpu().numpy())
    return np.concatenate(preds, axis=0)


def _filter_top_series(df: pd.DataFrame, max_series: int) -> pd.DataFrame:
    keep = df.groupby(config.ID_COLS).size().nlargest(max_series).index
    idx = pd.MultiIndex.from_frame(df[config.ID_COLS])
    return df[idx.isin(keep)].reset_index(drop=True)


def run_dl_backtest(
    df: pd.DataFrame,
    feature_cols: list = None,
    target_col: str = config.TARGET_COL,
    fold_defs=None,
    encoder_length: int = 28,
    epochs: int = 15,
    batch_size: int = 512,
    debug_max_folds: int | None = None,
    debug_num_epochs: int | None = None,
    debug_max_series: int | None = None,
):
    if fold_defs is None:
        fold_defs = get_validation_folds()
    if feature_cols is None:
        feature_cols = DL_FEATURE_COLS
    if debug_max_folds is not None:
        fold_defs = fold_defs[:debug_max_folds]

    effective_epochs = debug_num_epochs if debug_num_epochs is not None else epochs

    rows = []
    for fold in fold_defs:
        print(f"\n--- DL Fold {fold['fold_id']}: {fold['valid_start'].date()} → {fold['valid_end'].date()} ---")

        train_df, valid_df = train_valid_split_by_dates(
            df, fold["valid_start"], fold["valid_end"]
        )

        fold_df = df
        if debug_max_series is not None:
            fold_df = _filter_top_series(df, debug_max_series)
            train_df = _filter_top_series(train_df, debug_max_series)

        train_ds = build_sequences(train_df, feature_cols, target_col, encoder_length)
        if len(train_ds) == 0:
            print("  skipping — no training sequences")
            continue

        valid_ds = build_validation_sequences(
            fold_df, fold["valid_start"], fold["valid_end"],
            feature_cols, target_col, encoder_length,
        )
        if len(valid_ds) == 0:
            print("  skipping — no valid sequences")
            continue

        print(f"  Fold {fold['fold_id']}: train_rows={len(train_df)}, valid_rows={len(valid_df)}, "
              f"train_ds={len(train_ds)}, valid_ds={len(valid_ds)}")

        model = train_dl_model(train_ds, valid_ds, epochs=effective_epochs, batch_size=batch_size)
        pred_log = predict_dl_model(model, valid_ds)

        tgt = valid_ds.targets.numpy()
        w = valid_ds.weights.numpy()
        y_true_flat = np.expm1(tgt).flatten()
        y_pred_flat = np.clip(np.expm1(pred_log), 0, None).flatten()
        w_flat = np.repeat(w, config.HORIZON)

        score = nwrmsle(y_true_flat, y_pred_flat, w_flat)
        print(f"  NWRMSLE = {score:.5f}")
        rows.append({
            "model": "dl_gru",
            "fold_id": fold["fold_id"],
            "valid_start": str(fold["valid_start"].date()),
            "valid_end": str(fold["valid_end"].date()),
            "score": score,
        })

    return pd.DataFrame(rows)
