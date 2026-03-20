import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")

from src import config
from src.metrics import nwrmsle, prepare_sample_weights
from src.utils import save_csv


def make_results_table(
    baselines_path=None,
    lgbm_path=None,
    dl_path=None,
) -> pd.DataFrame:
    if baselines_path is None:
        baselines_path = config.TABLES / "baselines.csv"
    if lgbm_path is None:
        lgbm_path = config.TABLES / "lgbm_scores.csv"
    if dl_path is None:
        dl_path = config.TABLES / "dl_scores.csv"

    parts = [pd.read_csv(p) for p in [baselines_path, lgbm_path, dl_path] if p.exists()]
    if not parts:
        return pd.DataFrame()

    return (
        pd.concat(parts, ignore_index=True)
        .groupby("model")["score"]
        .agg(mean_score="mean", std_score="std")
        .reset_index()
        .sort_values("mean_score")
    )


def plot_model_comparison(summary: pd.DataFrame, out_path=None):
    if out_path is None:
        out_path = config.FIGURES / "model_comparison.png"
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(summary["model"], summary["mean_score"], xerr=summary["std_score"],
            color=sns.color_palette("Set2", len(summary)), edgecolor="black", linewidth=0.5)
    ax.set_xlabel("NWRMSLE (CV)")
    ax.set_title("Model comparison")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved → {out_path}")


def plot_ablation(ablation_path=None, out_path=None):
    if ablation_path is None:
        ablation_path = config.TABLES / "ablation.csv"
    if out_path is None:
        out_path = config.FIGURES / "ablation.png"
    if not ablation_path.exists():
        print(f"Ablation file not found: {ablation_path}")
        return

    summary = (
        pd.read_csv(ablation_path)
        .groupby("model")["score"]
        .agg(mean_score="mean", std_score="std")
        .reset_index()
        .sort_values("mean_score")
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(summary["model"], summary["mean_score"], xerr=summary["std_score"],
            color=sns.color_palette("Pastel1", len(summary)), edgecolor="black", linewidth=0.5)
    ax.set_xlabel("NWRMSLE (CV)")
    ax.set_title("Ablation study")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved → {out_path}")


def segment_error_analysis(
    valid_df: pd.DataFrame,
    y_pred: np.ndarray,
    out_path=None,
) -> pd.DataFrame:
    if out_path is None:
        out_path = config.TABLES / "segment_errors.csv"

    df = valid_df.copy()
    df["y_pred"] = y_pred
    rows = []

    for promo_val, label in [(1, "promo"), (0, "non-promo")]:
        sub = df[df["onpromotion"] == promo_val]
        if sub.empty:
            continue
        rows.append({
            "segment": label,
            "n_rows": len(sub),
            "nwrmsle": nwrmsle(sub[config.TARGET_COL].values, sub["y_pred"].values,
                               prepare_sample_weights(sub)),
        })

    for per_val, label in [(1, "perishable"), (0, "non-perishable")]:
        sub = df[df["perishable"] == per_val]
        if sub.empty:
            continue
        rows.append({
            "segment": label,
            "n_rows": len(sub),
            "nwrmsle": nwrmsle(sub[config.TARGET_COL].values, sub["y_pred"].values,
                               prepare_sample_weights(sub)),
        })

    if "family" in df.columns:
        family_scores = [
            {
                "segment": f"family:{fam}",
                "n_rows": len(grp),
                "nwrmsle": nwrmsle(grp[config.TARGET_COL].values, grp["y_pred"].values,
                                   prepare_sample_weights(grp)),
            }
            for fam, grp in df.groupby("family")
        ]
        rows.extend(sorted(family_scores, key=lambda x: x["nwrmsle"], reverse=True)[:10])

    result = pd.DataFrame(rows)
    save_csv(result, out_path)
    print(f"Saved → {out_path}")
    return result


def plot_segment_errors(segment_df: pd.DataFrame, out_path=None):
    if out_path is None:
        out_path = config.FIGURES / "segment_errors.png"
    fig, ax = plt.subplots(figsize=(8, max(4, len(segment_df) * 0.35)))
    ax.barh(segment_df["segment"], segment_df["nwrmsle"],
            color=sns.color_palette("coolwarm", len(segment_df)))
    ax.set_xlabel("NWRMSLE")
    ax.set_title("Error by segment")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved → {out_path}")


def save_feature_importance(model, out_path=None):
    if out_path is None:
        out_path = config.FIGURES / "feature_importance.png"
    imp = pd.DataFrame({
        "feature": model.feature_name(),
        "importance": model.feature_importance("gain"),
    }).sort_values("importance", ascending=False)
    fig, ax = plt.subplots(figsize=(8, max(4, len(imp) * 0.3)))
    ax.barh(imp["feature"], imp["importance"])
    ax.set_xlabel("Gain")
    ax.set_title("LightGBM feature importance")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved → {out_path}")
    return imp
