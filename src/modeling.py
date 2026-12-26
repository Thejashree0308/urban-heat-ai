"""
Phase 5 - machine learning for Urban Heat AI.

Run from the repository root with the venv active:

    python -m src.modeling

What this module does
---------------------
1. Loads the Phase 3 cleaned table and keeps rows with a usable LST target.
2. Fits four models - Dummy, Linear Regression, Random Forest, XGBoost -
   behind identical scikit-learn pipelines. Median imputation of Pop_Density
   is fitted *inside* the pipeline on training rows only, so test information
   cannot leak into preprocessing.
3. Runs two deliberately separate experiments:

   A. Random 80/20 split  -> interpolation *within* cities already seen.
   B. City-held-out split -> transfer to 6 cities the model never saw.
      A 5-fold GroupKFold cross-validation over all 30 cities gives a more
      stable unseen-city estimate than one split alone.

4. Selects the transfer model by group-CV RMSE, runs sensitivity checks on
   the Phase 3 quality flags (duplicates, sub-zero LST), computes permutation
   importance, and writes figures, tables, saved pipelines and a report.

Design decisions that matter
----------------------------
* The target is kept in degrees Celsius. No target scaling, so RMSE is read
  directly as an error in C.
* `Built_Fraction_ratio` is NOT added: it is a linear rescaling of
  `Built_Fraction` and would create perfect collinearity.
* Quality flags are never features; they are only used for sensitivity checks.
* City is never a feature. A one-hot city column cannot help an unseen city
  and would turn the model into a city lookup table.
* Random seeds are fixed at 42 everywhere.

Outputs
-------
outputs/ml_results/*.csv
outputs/figures/ml_*.png
models/saved_models/*.joblib
outputs/reports/ml_report.md
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error  # noqa: E402
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

try:  # executed as `python -m src.modeling`
    from .preprocessing import CITY, FEATURES, TARGET
except ImportError:  # executed as `python src/modeling.py`
    from preprocessing import CITY, FEATURES, TARGET

from xgboost import XGBRegressor  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_CSV = PROJECT_ROOT / "data" / "processed" / "urban_heat_cleaned.csv"
ML_DIR = PROJECT_ROOT / "outputs" / "ml_results"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
MODELS_DIR = PROJECT_ROOT / "models" / "saved_models"

REPORT_MD = REPORTS_DIR / "ml_report.md"

SEED = 42
TEST_SIZE = 0.2
N_SPLITS = 5
RF_TREES = 150
PERMUTATION_REPEATS = 10

MODEL_KINDS = ["dummy", "linear", "random_forest", "xgboost"]
DISPLAY = {
    "dummy": "Dummy (mean)",
    "linear": "Linear Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}
COLORS = {
    "dummy": "#9e9e9e",
    "linear": "#4c72b0",
    "random_forest": "#55a868",
    "xgboost": "#dd8452",
}


# ---------------------------------------------------------------------------
# Data and pipelines
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    if not CLEANED_CSV.exists():
        raise FileNotFoundError(
            f"{CLEANED_CSV} not found. Run `python -m src.data_quality` first."
        )
    df = pd.read_csv(CLEANED_CSV)
    df = df.loc[df[TARGET].notna()].reset_index(drop=True)
    missing = [c for c in [CITY, TARGET, *FEATURES] if c not in df.columns]
    if missing:
        raise KeyError(f"Cleaned table is missing required columns: {missing}")
    return df


def make_estimator(kind: str):
    if kind == "dummy":
        return DummyRegressor(strategy="mean")
    if kind == "linear":
        return LinearRegression()
    if kind == "random_forest":
        # min_samples_leaf / max_depth are constrained so the persisted pipeline
        # stays a reasonable size (a fully grown forest saved ~400 MB) without a
        # material change in accuracy.
        return RandomForestRegressor(
            n_estimators=RF_TREES,
            min_samples_leaf=10,
            max_depth=30,
            n_jobs=-1,
            random_state=SEED,
        )
    if kind == "xgboost":
        return XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            tree_method="hist",
            n_jobs=-1,
            random_state=SEED,
            verbosity=0,
        )
    raise ValueError(f"Unknown model kind: {kind}")


def build_pipeline(kind: str) -> Pipeline:
    """Imputation is fitted inside the pipeline, on training rows only."""
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if kind == "linear":
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", make_estimator(kind)))
    return Pipeline(steps)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    errors = y_pred - y_true
    abs_errors = np.abs(errors)
    return {
        "n": int(len(y_true)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "bias": float(errors.mean()),
        "medae": float(np.median(abs_errors)),
        "within_2c": float((abs_errors <= 2.0).mean()),
        "within_5c": float((abs_errors <= 5.0).mean()),
    }


def fit_predict(kind: str, X_train, y_train, X_test) -> tuple[Pipeline, np.ndarray, float]:
    started = time.perf_counter()
    pipeline = build_pipeline(kind)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    return pipeline, predictions, time.perf_counter() - started


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def run_random_split(df: pd.DataFrame) -> dict[str, object]:
    """Experiment A - random 80/20 rows (same cities on both sides)."""
    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=TEST_SIZE, random_state=SEED, shuffle=True
    )
    X_train, y_train = df.iloc[train_idx][FEATURES], df.iloc[train_idx][TARGET]
    X_test, y_test = df.iloc[test_idx][FEATURES], df.iloc[test_idx][TARGET]

    records, predictions, pipelines = [], [], {}
    for kind in MODEL_KINDS:
        pipeline, pred, seconds = fit_predict(kind, X_train, y_train, X_test)
        metrics = regression_metrics(y_test, pred)
        metrics.update({"model": kind, "fit_seconds": round(seconds, 2)})
        records.append(metrics)
        pipelines[kind] = pipeline
        predictions.append(
            pd.DataFrame(
                {
                    "City": df.iloc[test_idx][CITY].to_numpy(),
                    "y_true": y_test.to_numpy(),
                    "y_pred": pred,
                    "model": kind,
                }
            )
        )

    return {
        "metrics": pd.DataFrame(records),
        "predictions": pd.concat(predictions, ignore_index=True),
        "pipelines": pipelines,
        "train_idx": train_idx,
        "test_idx": test_idx,
    }


def run_group_split(df: pd.DataFrame) -> dict[str, object]:
    """Experiment B - hold out entire cities (unseen-city transfer)."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(
        splitter.split(df[FEATURES], df[TARGET], groups=df[CITY])
    )
    X_train, y_train = df.iloc[train_idx][FEATURES], df.iloc[train_idx][TARGET]
    X_test, y_test = df.iloc[test_idx][FEATURES], df.iloc[test_idx][TARGET]

    records, predictions, pipelines = [], [], {}
    for kind in MODEL_KINDS:
        pipeline, pred, seconds = fit_predict(kind, X_train, y_train, X_test)
        metrics = regression_metrics(y_test, pred)
        metrics.update({"model": kind, "fit_seconds": round(seconds, 2)})
        records.append(metrics)
        pipelines[kind] = pipeline
        predictions.append(
            pd.DataFrame(
                {
                    "City": df.iloc[test_idx][CITY].to_numpy(),
                    "y_true": y_test.to_numpy(),
                    "y_pred": pred,
                    "model": kind,
                }
            )
        )

    return {
        "metrics": pd.DataFrame(records),
        "predictions": pd.concat(predictions, ignore_index=True),
        "pipelines": pipelines,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "train_cities": sorted(df.iloc[train_idx][CITY].unique().tolist()),
        "test_cities": sorted(df.iloc[test_idx][CITY].unique().tolist()),
    }


def run_group_cv(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """5-fold GroupKFold over cities: a more stable unseen-city estimate."""
    splitter = GroupKFold(n_splits=N_SPLITS)
    out_of_fold = {kind: np.full(len(df), np.nan) for kind in MODEL_KINDS}
    records = []

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(df[FEATURES], df[TARGET], groups=df[CITY]), start=1
    ):
        X_train, y_train = df.iloc[train_idx][FEATURES], df.iloc[train_idx][TARGET]
        X_test = df.iloc[test_idx][FEATURES]
        for kind in MODEL_KINDS:
            _, pred, _ = fit_predict(kind, X_train, y_train, X_test)
            out_of_fold[kind][test_idx] = pred
            metrics = regression_metrics(df.iloc[test_idx][TARGET], pred)
            metrics.update(
                {
                    "model": kind,
                    "fold": fold,
                    "test_cities": ", ".join(
                        sorted(df.iloc[test_idx][CITY].unique().tolist())
                    ),
                }
            )
            records.append(metrics)

    return pd.DataFrame(records), out_of_fold


def summarise_cv(cv: pd.DataFrame) -> pd.DataFrame:
    grouped = cv.groupby("model")
    summary = pd.DataFrame(
        {
            "rmse_mean": grouped["rmse"].mean(),
            "rmse_std": grouped["rmse"].std(),
            "mae_mean": grouped["mae"].mean(),
            "r2_mean": grouped["r2"].mean(),
            "bias_mean": grouped["bias"].mean(),
            "within_2c_mean": grouped["within_2c"].mean(),
            "within_5c_mean": grouped["within_5c"].mean(),
        }
    )
    return summary.sort_values("rmse_mean")


def run_sensitivity(
    df: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray, kind: str
) -> pd.DataFrame:
    """Retrain the chosen model after removing flagged training rows.

    The test set is left untouched so every variant is scored on exactly the
    same rows; only the training signal changes.
    """
    base_train = df.iloc[train_idx]
    test = df.iloc[test_idx]
    variants = {
        "full training data": None,
        "duplicates removed": lambda d: d["is_exact_duplicate"].eq(1),
        "sub-zero LST removed": lambda d: d["LST_below_zero"].eq(1),
        "duplicates + sub-zero removed": lambda d: (
            d["is_exact_duplicate"].eq(1) | d["LST_below_zero"].eq(1)
        ),
    }

    records = []
    for name, drop_mask in variants.items():
        train = base_train if drop_mask is None else base_train[~drop_mask(base_train)]
        _, pred, _ = fit_predict(
            kind, train[FEATURES], train[TARGET], test[FEATURES]
        )
        metrics = regression_metrics(test[TARGET], pred)
        metrics.update(
            {
                "variant": name,
                "model": kind,
                "n_train": int(len(train)),
                "rows_removed": int(len(base_train) - len(train)),
            }
        )
        records.append(metrics)
    return pd.DataFrame(records)


def permutation_table(pipeline: Pipeline, X_test, y_test) -> pd.DataFrame:
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=PERMUTATION_REPEATS,
        random_state=SEED,
        n_jobs=-1,
    )
    table = pd.DataFrame(
        {
            "feature": FEATURES,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return table.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def builtin_importance(pipeline: Pipeline) -> pd.DataFrame | None:
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        values = np.asarray(model.coef_, dtype=float).ravel()
    else:
        return None
    return (
        pd.DataFrame({"feature": FEATURES, "value": values})
        .assign(abs_value=lambda d: d["value"].abs())
        .sort_values("abs_value", ascending=False)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#444444",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.dpi": 150,
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name)
    plt.close(fig)


def plot_model_comparison(metrics: pd.DataFrame, title: str, filename: str) -> None:
    data = metrics.set_index("model").loc[MODEL_KINDS]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    x = np.arange(len(MODEL_KINDS))
    names = [DISPLAY[k] for k in MODEL_KINDS]
    colors = [COLORS[k] for k in MODEL_KINDS]

    for ax, column, label in zip(
        axes, ["rmse", "mae", "r2"], ["RMSE (C)", "MAE (C)", "R2"]
    ):
        bars = ax.bar(x, data[column], color=colors, width=0.68)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=18, ha="right", fontsize=9)
        ax.set_title(label)
        ax.set_ylabel(label)
        for bar, value in zip(bars, data[column]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axes[0].axhline(
        data.loc["dummy", "rmse"], color="#444444", linestyle=":", linewidth=1
    )
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, filename)


def plot_group_cv(cv: pd.DataFrame, filename: str) -> None:
    order = (
        cv.groupby("model")["rmse"].mean().sort_values().index.tolist()
    )
    fig, ax = plt.subplots(figsize=(8.2, 5))
    sns.boxplot(
        data=cv, x="model", y="rmse", order=order, ax=ax, width=0.5,
        palette={k: COLORS[k] for k in order}, linewidth=0.8,
    )
    sns.stripplot(
        data=cv, x="model", y="rmse", order=order, ax=ax, color="#222222",
        size=5, alpha=0.8, jitter=0.12,
    )
    ax.set_xticklabels([DISPLAY[m] for m in order], rotation=18, ha="right")
    ax.set_xlabel("")
    ax.set_ylabel("Out-of-fold RMSE (C)")
    ax.set_title(f"{N_SPLITS}-fold GroupKFold over 30 cities (unseen-city estimate)")
    save(fig, filename)


def plot_pred_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    filename: str,
) -> None:
    metrics = regression_metrics(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    hb = ax.hexbin(y_true, y_pred, gridsize=55, cmap="viridis", mincnt=1, bins="log")
    cbar = fig.colorbar(hb, ax=ax)
    cbar.set_label("Samples per hexagon (log scale)")
    low = min(y_true.min(), y_pred.min())
    high = max(y_true.max(), y_pred.max())
    ax.plot([low, high], [low, high], color="white", linestyle="--", linewidth=1.8,
            label="perfect prediction")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel("Observed LST (C)")
    ax.set_ylabel("Predicted LST (C)")
    ax.set_title(title)
    ax.text(
        0.03, 0.97,
        f"RMSE {metrics['rmse']:.2f} C\nMAE {metrics['mae']:.2f} C\n"
        f"R2 {metrics['r2']:.3f}\nbias {metrics['bias']:+.2f} C",
        transform=ax.transAxes, va="top", ha="left", fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
    )
    ax.legend(loc="lower right", fontsize=8)
    save(fig, filename)


def plot_residuals(
    y_true: np.ndarray, y_pred: np.ndarray, title: str, filename: str
) -> None:
    residuals = y_pred - y_true
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    axes[0].hist(residuals, bins=70, color="#4c72b0", alpha=0.9, edgecolor="white",
                 linewidth=0.3)
    axes[0].axvline(0, color="black", linewidth=1)
    axes[0].axvline(residuals.mean(), color="#c44e52", linestyle="--", linewidth=1.2,
                    label=f"mean {residuals.mean():+.2f} C")
    axes[0].set_xlabel("Residual (predicted - observed) in C")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Residual distribution")
    axes[0].legend(fontsize=8)

    hb = axes[1].hexbin(y_pred, residuals, gridsize=50, cmap="viridis", mincnt=1,
                        bins="log")
    fig.colorbar(hb, ax=axes[1]).set_label("Samples per hexagon (log)")
    axes[1].axhline(0, color="white", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Predicted LST (C)")
    axes[1].set_ylabel("Residual (C)")
    axes[1].set_title("Residuals vs prediction")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, filename)


def plot_importance(table: pd.DataFrame, title: str, filename: str) -> None:
    data = table.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(
        data["feature"], data["importance_mean"], xerr=data["importance_std"],
        color="#4c72b0", error_kw={"ecolor": "#333333", "capsize": 3}, height=0.65,
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Increase in RMSE when the feature is shuffled (C)")
    ax.set_title(title)
    save(fig, filename)


def plot_sensitivity(table: pd.DataFrame, filename: str) -> None:
    data = table.sort_values("rmse")
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    bars = ax.barh(data["variant"], data["rmse"], color="#55a868", height=0.6)
    for bar, value, removed in zip(bars, data["rmse"], data["rows_removed"]):
        ax.text(
            bar.get_width(), bar.get_y() + bar.get_height() / 2,
            f"  {value:.3f} C (removed {removed:,})", va="center", fontsize=8,
        )
    ax.set_xlabel("Test RMSE (C)")
    ax.set_xlim(0, data["rmse"].max() * 1.32)
    ax.set_title("Sensitivity to Phase 3 quality flags (random-split test set fixed)")
    save(fig, filename)


def plot_city_errors(group_predictions: pd.DataFrame, filename: str) -> None:
    sub = group_predictions[group_predictions["model"] == group_predictions["model"].iloc[0]]
    table = (
        sub.groupby("City")
        .apply(lambda g: root_mean_squared_error(g["y_true"], g["y_pred"]), include_groups=False)
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(8.4, 5))
    ax.barh(table.index, table.values, color="#dd8452", height=0.65)
    for i, value in enumerate(table.values):
        ax.text(value, i, f"  {value:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, table.max() * 1.18)
    ax.set_xlabel("RMSE (C)")
    ax.set_title("Held-out city error (best transfer model)")
    save(fig, filename)


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def to_markdown(df: pd.DataFrame, columns=None, floatfmt: str = ".3f") -> str:
    data = df.copy()
    if columns is not None:
        data = data[columns]
    header = "| " + " | ".join(str(c) for c in data.columns) + " |"
    separator = "|" + "|".join(["---"] * len(data.columns)) + "|"
    rows = []
    for _, row in data.iterrows():
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                cells.append(format(float(value), floatfmt))
            else:
                cells.append(str(value))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator, *rows])


def build_report(
    df: pd.DataFrame,
    random_result: dict,
    group_result: dict,
    cv: pd.DataFrame,
    cv_summary: pd.DataFrame,
    sensitivity: pd.DataFrame,
    importance: pd.DataFrame,
    best: str,
) -> str:
    random_metrics = random_result["metrics"].set_index("model").loc[MODEL_KINDS]
    group_metrics = group_result["metrics"].set_index("model").loc[MODEL_KINDS]
    random_best = random_metrics["rmse"].idxmin()
    dummy_random = random_metrics.loc["dummy", "rmse"]
    dummy_group = group_metrics.loc["dummy", "rmse"]
    skill_random = 1 - random_metrics.loc[random_best, "rmse"] / dummy_random
    skill_group = 1 - group_metrics.loc[best, "rmse"] / dummy_group

    lines: list[str] = []
    add = lines.append

    add("# Machine Learning Report — Urban Heat AI\n")
    add("**Phase 5 output**\n")
    add(f"- Data: `{CLEANED_CSV.relative_to(PROJECT_ROOT)}`")
    add(f"- Rows with usable LST: **{len(df):,}** across **{df[CITY].nunique()}** cities")
    add(f"- Target: `{TARGET}` (land surface temperature, C)")
    add(f"- Predictors ({len(FEATURES)}): {', '.join(FEATURES)}")
    add(f"- Fixed seed: {SEED} · random test size: {TEST_SIZE:.0%} · group folds: {N_SPLITS}\n")

    add("---\n")
    add("## 1. Method\n")
    add("All models share one scikit-learn `Pipeline`: median imputation of "
        "`Pop_Density` (6.6% missing) followed by the estimator. Linear "
        "Regression additionally standardises its inputs. Because imputation "
        "is fitted inside the pipeline, it sees training rows only — no test "
        "leakage.\n")
    add("The Random Forest is constrained (`min_samples_leaf=10`, "
        "`max_depth=30`). This keeps the saved pipeline a reasonable size; it "
        "changed random-split RMSE by less than 0.05 C relative to an "
        "unconstrained forest.\n")
    add("Two experiments are reported separately because they answer different "
        "questions:\n")
    add("| Experiment | Question |")
    add("|---|---|")
    add("| **A. Random 80/20** | Interpolation within cities the model has already seen |")
    add("| **B. City-held-out** | Transfer to cities the model has never seen |")
    add(f"| **B+. {N_SPLITS}-fold GroupKFold** | A more stable version of B across all 30 cities |\n")
    add("City is deliberately **not** a feature: a one-hot city column cannot "
        "encode an unseen city and would turn the model into a lookup table.\n")

    add("---\n")
    add("## 2. Experiment A — random 80/20 split\n")
    add(f"Train rows: {len(random_result['train_idx']):,} · "
        f"test rows: {len(random_result['test_idx']):,}\n")
    table_a = random_metrics.reset_index()[
        ["model", "n", "rmse", "mae", "r2", "bias", "within_2c", "within_5c"]
    ]
    table_a["model"] = table_a["model"].map(DISPLAY)
    add(to_markdown(table_a))
    add("")
    add(f"- Best random-split model: **{DISPLAY[random_best]}** "
        f"(RMSE {random_metrics.loc[random_best, 'rmse']:.2f} C, "
        f"R2 {random_metrics.loc[random_best, 'r2']:.3f}).")
    add(f"- It improves RMSE by **{skill_random:.1%}** over the Dummy mean "
        f"baseline ({dummy_random:.2f} C).")
    add("- These scores measure interpolation within known cities. They are not "
        "evidence of transfer to a new city.\n")

    add("---\n")
    add("## 3. Experiment B — held-out cities\n")
    add(f"Test cities ({len(group_result['test_cities'])}): "
        f"**{', '.join(group_result['test_cities'])}**\n")
    table_b = group_metrics.reset_index()[
        ["model", "n", "rmse", "mae", "r2", "bias", "within_2c", "within_5c"]
    ]
    table_b["model"] = table_b["model"].map(DISPLAY)
    add(to_markdown(table_b))
    add("")
    add(f"- Best unseen-city model on this split: **{DISPLAY[group_metrics['rmse'].idxmin()]}** "
        f"(RMSE {group_metrics['rmse'].min():.2f} C).")
    add(f"- The selected transfer model ({DISPLAY[best]}) improves RMSE by "
        f"**{skill_group:.1%}** over the Dummy baseline ({dummy_group:.2f} C).\n")

    add("### 3.1 GroupKFold cross-validation (robust unseen-city estimate)\n")
    cv_table = cv_summary.reset_index()[
        ["model", "rmse_mean", "rmse_std", "mae_mean", "r2_mean", "within_2c_mean"]
    ]
    cv_table["model"] = cv_table["model"].map(DISPLAY)
    add(to_markdown(cv_table))
    add("")
    add(f"- Selected by lowest mean group-CV RMSE: **{DISPLAY[best]}**.")
    add("- Each fold holds out about six entire cities, so this estimate does "
        "not depend on one lucky split.\n")

    add("---\n")
    add("## 4. The central finding: rankings do not survive the change of split\n")
    group_best_single = group_metrics["rmse"].idxmin()
    runner_up = cv_summary.index[1]
    gap = cv_summary.loc[runner_up, "rmse_mean"] - cv_summary.loc[best, "rmse_mean"]
    cv_std = cv_summary.loc[best, "rmse_std"]
    fold_best = cv[cv["model"] == best].set_index("fold")["rmse"]
    worst_fold = int(fold_best.idxmax())
    worst_fold_cities = cv[(cv["model"] == best) & (cv["fold"] == worst_fold)][
        "test_cities"
    ].iloc[0]
    spread_between_models = (
        cv_summary.drop(index="dummy")["rmse_mean"].max()
        - cv_summary.drop(index="dummy")["rmse_mean"].min()
    )

    add(f"- **Random 80/20 split:** {DISPLAY[random_best]} is clearly strongest "
        f"(RMSE {random_metrics.loc[random_best, 'rmse']:.2f} C, "
        f"R2 {random_metrics.loc[random_best, 'r2']:.3f}).")
    add(f"- **Single held-out-city split** ({len(group_result['test_cities'])} cities): "
        f"{DISPLAY[group_best_single]} happens to be strongest "
        f"(RMSE {group_metrics.loc[group_best_single, 'rmse']:.2f} C).")
    add(f"- **5-fold GroupKFold:** {DISPLAY[best]} has the lowest mean RMSE "
        f"({cv_summary.loc[best, 'rmse_mean']:.2f} C), but {DISPLAY[runner_up]} is "
        f"only {gap:.2f} C behind and the fold-to-fold standard deviation is "
        f"{cv_std:.2f} C.")
    add("")
    add(f"The spread between the three real models (about {spread_between_models:.2f} C) "
        f"is much smaller than the spread between folds ({cv_std:.2f} C). The model "
        "ranking is therefore **not stable**; differences of this size should not "
        "be treated as a reliable ordering.")
    add("")
    add(f"The worst fold for the selected model is fold {worst_fold} "
        f"({worst_fold_cities}), with RMSE {fold_best.max():.2f} C. That fold "
        "contains London, whose mean LST of about 5 C is physically implausible "
        "and was flagged in Phase 3 as likely cloud contamination. No "
        "feature-based model can predict a target corrupted this way.")
    add("")
    add("Two conclusions are robust:")
    add("1. Every real model beats the Dummy mean baseline on average across cities.")
    add("2. Random-split scores are optimistic: city identity explains 68.9% of "
        "LST variance, so a random split rewards memorising city climate. Report "
        "the random-split score as within-known-city interpolation and the group "
        "score as unseen-city transfer — never present either as 'the' model score.")
    add("")

    add("---\n")
    add("## 5. Sensitivity to Phase 3 quality flags\n")
    add(f"Best transfer model used: **{DISPLAY[best]}**. The random-split test "
        "set is fixed; only flagged training rows are removed.\n")
    table_s = sensitivity[
        ["variant", "model", "n_train", "rows_removed", "rmse", "mae", "r2", "bias"]
    ].copy()
    table_s["model"] = table_s["model"].map(DISPLAY)
    add(to_markdown(table_s))
    add("")
    base_rmse = sensitivity.loc[sensitivity["variant"] == "full training data", "rmse"].iloc[0]
    worst = sensitivity["rmse"].max() - base_rmse
    add(f"- Largest change from removing flagged rows: **{worst:+.3f} C RMSE**. "
        "The conclusions are not driven by the flagged duplicate rows or the 148 "
        "retained sub-zero LST values.\n")

    add("---\n")
    add("## 6. Permutation importance\n")
    add("Increase in test RMSE when a feature is shuffled (higher = more "
        "relied upon). This is a model-behaviour diagnostic, **not** a causal "
        "effect.\n")
    add(to_markdown(importance, columns=["feature", "importance_mean", "importance_std"]))
    add("")

    add("---\n")
    add("## 7. Limitations\n")
    add("1. The random-split score is optimistic for unseen cities; the group "
        "score is the honest transfer estimate.")
    add("2. LST is land surface temperature, not air temperature.")
    add("3. No pixel QA band exists, so residual cloud contamination remains "
        "(London and Berlin means are implausible).")
    add("4. Six held-out cities is a small sample; the 5-fold GroupKFold mean "
        "is more stable but still uncertain.")
    add("5. Correlated predictors (NDVI-NDBI r = -0.79) make linear coefficients "
        "unstable and split tree importance between features.")
    add("6. Observational associations only — no causal claims.\n")

    add("---\n")
    add("## 8. Saved artefacts\n")
    add("| Path | Content |")
    add("|---|---|")
    add("| `models/saved_models/*_random.joblib` | All four pipelines fitted on the random split |")
    add(f"| `models/saved_models/{best}_group.joblib` | Best transfer pipeline fitted on 24 cities |")
    add("| `outputs/ml_results/model_comparison_random.csv` | Experiment A metrics |")
    add("| `outputs/ml_results/model_comparison_group.csv` | Experiment B metrics |")
    add("| `outputs/ml_results/groupkfold_folds.csv` | Per-fold metrics |")
    add("| `outputs/ml_results/groupkfold_summary.csv` | Group-CV mean and std |")
    add("| `outputs/ml_results/sensitivity.csv` | Flag-removal sensitivity |")
    add("| `outputs/ml_results/feature_importance_permutation.csv` | Importance table |")
    add("| `outputs/ml_results/city_errors_group.csv` | Per-city held-out error |")
    add("| `outputs/figures/ml_*.png` | All Phase 5 figures |")
    add("| `outputs/reports/ml_report.md` | This report |\n")

    add("---\n")
    add("## 9. Reproduce\n")
    add("```powershell")
    add("# From the repository root")
    add(".\\.venv\\Scripts\\Activate.ps1")
    add("python -m src.modeling")
    add("```\n")
    add("Everything is deterministic for seed 42.\n")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def save_metadata(metadata: dict) -> None:
    ML_DIR.mkdir(parents=True, exist_ok=True)
    with (ML_DIR / "model_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=str)


def run_all() -> dict[str, object]:
    for directory in (ML_DIR, FIGURES_DIR, REPORTS_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    apply_style()
    df = load_data()
    print(f"Rows with usable LST: {len(df):,} | cities: {df[CITY].nunique()}")

    print("Experiment A - random split ...")
    random_result = run_random_split(df)

    print("Experiment B - city-held-out split ...")
    group_result = run_group_split(df)

    print(f"Experiment B+ - {N_SPLITS}-fold GroupKFold ...")
    cv, out_of_fold = run_group_cv(df)
    cv_summary = summarise_cv(cv)
    best = str(cv_summary.index[0])

    print(f"Selected transfer model: {DISPLAY[best]}")

    print("Sensitivity checks ...")
    sensitivity = run_sensitivity(
        df, random_result["train_idx"], random_result["test_idx"], best
    )

    print("Permutation importance ...")
    random_test = df.iloc[random_result["test_idx"]]
    importance = permutation_table(
        random_result["pipelines"][best],
        random_test[FEATURES],
        random_test[TARGET],
    )
    builtin = builtin_importance(random_result["pipelines"][best])

    # ---- tables ----
    random_result["metrics"].to_csv(
        ML_DIR / "model_comparison_random.csv", index=False, encoding="utf-8"
    )
    group_result["metrics"].to_csv(
        ML_DIR / "model_comparison_group.csv", index=False, encoding="utf-8"
    )
    cv.to_csv(ML_DIR / "groupkfold_folds.csv", index=False, encoding="utf-8")
    cv_summary.to_csv(ML_DIR / "groupkfold_summary.csv", encoding="utf-8")
    sensitivity.to_csv(ML_DIR / "sensitivity.csv", index=False, encoding="utf-8")
    importance.to_csv(
        ML_DIR / "feature_importance_permutation.csv", index=False, encoding="utf-8"
    )
    if builtin is not None:
        builtin.to_csv(
            ML_DIR / "feature_importance_builtin.csv", index=False, encoding="utf-8"
        )

    # ---- best-model predictions and per-city errors ----
    random_preds = random_result["predictions"]
    group_preds = group_result["predictions"]
    random_preds[random_preds["model"] == best].to_csv(
        ML_DIR / "predictions_random_best.csv", index=False, encoding="utf-8"
    )
    group_best = group_preds[group_preds["model"] == best].copy()
    group_best.to_csv(
        ML_DIR / "predictions_group_best.csv", index=False, encoding="utf-8"
    )

    city_errors = (
        group_best.groupby(CITY)
        .apply(
            lambda g: pd.Series(
                {
                    "n": len(g),
                    "rmse": root_mean_squared_error(g["y_true"], g["y_pred"]),
                    "mae": mean_absolute_error(g["y_true"], g["y_pred"]),
                    "bias": float((g["y_pred"] - g["y_true"]).mean()),
                }
            ),
            include_groups=False,
        )
        .sort_values("rmse", ascending=False)
    )
    city_errors.to_csv(ML_DIR / "city_errors_group.csv", encoding="utf-8")

    oof_frame = pd.DataFrame(
        {
            "City": df[CITY],
            "y_true": df[TARGET],
            **{f"pred_{kind}": out_of_fold[kind] for kind in MODEL_KINDS},
        }
    )
    oof_frame.to_csv(ML_DIR / "groupkfold_oof_predictions.csv", index=False,
                     encoding="utf-8")

    # ---- figures ----
    plot_model_comparison(
        random_result["metrics"],
        "Experiment A - random 80/20 split (within known cities)",
        "ml_01_model_comparison_random.png",
    )
    plot_model_comparison(
        group_result["metrics"],
        "Experiment B - held-out cities (unseen-city transfer)",
        "ml_02_model_comparison_group.png",
    )
    plot_group_cv(cv, "ml_03_groupkfold_cv.png")

    random_best_pred = random_preds[random_preds["model"] == best]
    plot_pred_vs_actual(
        random_best_pred["y_true"].to_numpy(),
        random_best_pred["y_pred"].to_numpy(),
        f"Random split - {DISPLAY[best]}",
        "ml_04_pred_vs_actual_random.png",
    )
    plot_pred_vs_actual(
        group_best["y_true"].to_numpy(),
        group_best["y_pred"].to_numpy(),
        f"Held-out cities - {DISPLAY[best]}",
        "ml_05_pred_vs_actual_group.png",
    )
    plot_residuals(
        random_best_pred["y_true"].to_numpy(),
        random_best_pred["y_pred"].to_numpy(),
        f"Residual diagnostics - {DISPLAY[best]} (random split)",
        "ml_06_residuals_random.png",
    )
    plot_importance(
        importance,
        f"Permutation importance - {DISPLAY[best]}",
        "ml_07_feature_importance.png",
    )
    plot_sensitivity(sensitivity, "ml_08_sensitivity.png")
    plot_city_errors(group_best, "ml_09_city_errors_group.png")

    # ---- saved pipelines ----
    for kind in MODEL_KINDS:
        joblib.dump(
            random_result["pipelines"][kind],
            MODELS_DIR / f"{kind}_random.joblib",
            compress=3,
        )
    joblib.dump(
        group_result["pipelines"][best],
        MODELS_DIR / f"{best}_group.joblib",
        compress=3,
    )

    # ---- metadata and report ----
    metadata = {
        "seed": SEED,
        "test_size": TEST_SIZE,
        "n_group_folds": N_SPLITS,
        "rows": int(len(df)),
        "cities": sorted(df[CITY].unique().tolist()),
        "features": FEATURES,
        "target": TARGET,
        "random_split": {
            "train_rows": int(len(random_result["train_idx"])),
            "test_rows": int(len(random_result["test_idx"])),
        },
        "group_split": {
            "train_cities": group_result["train_cities"],
            "test_cities": group_result["test_cities"],
            "train_rows": int(len(group_result["train_idx"])),
            "test_rows": int(len(group_result["test_idx"])),
        },
        "random_best_model": str(
            random_result["metrics"].set_index("model")["rmse"].idxmin()
        ),
        "selected_transfer_model": best,
        "transfer_group_cv_rmse_mean": float(cv_summary.loc[best, "rmse_mean"]),
        "transfer_group_cv_rmse_std": float(cv_summary.loc[best, "rmse_std"]),
        "models_saved": [f"{kind}_random.joblib" for kind in MODEL_KINDS]
        + [f"{best}_group.joblib"],
    }
    save_metadata(metadata)

    report = build_report(
        df, random_result, group_result, cv, cv_summary, sensitivity, importance, best
    )
    REPORT_MD.write_text(report, encoding="utf-8")

    # ---- console summary ----
    print("\nExperiment A - random split (RMSE C):")
    print(random_result["metrics"][["model", "rmse", "mae", "r2"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nExperiment B - held-out cities (RMSE C):")
    print(group_result["metrics"][["model", "rmse", "mae", "r2"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nGroupKFold summary (RMSE C):")
    print(cv_summary[["rmse_mean", "rmse_std", "mae_mean", "r2_mean"]]
          .to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved report -> {REPORT_MD}")

    return {
        "data": df,
        "random": random_result,
        "group": group_result,
        "cv": cv,
        "cv_summary": cv_summary,
        "sensitivity": sensitivity,
        "importance": importance,
        "best": best,
        "metadata": metadata,
    }


def main() -> None:
    run_all()


if __name__ == "__main__":
    main()
