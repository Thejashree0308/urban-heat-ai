"""
Phase 6 - explainable AI with SHAP for Urban Heat AI.

Run from the repository root with the venv active:

    python -m src.explainability

What this module does
---------------------
1. Loads the Phase 5 pipelines and the Phase 3 cleaned table.
2. Explains the selected tree model globally with SHAP:
     - mean absolute SHAP value per feature (global importance),
     - beeswarm and bar summaries,
     - dependence plots for the strongest features,
     - a SHAP heatmap.
3. Compares global importance across XGBoost, Random Forest and Linear
   Regression on one common sample. This is a robustness check, not a model
   selection exercise.
4. Produces local waterfall explanations for four contrasting rows:
     hottest observed, coldest observed, largest error, and a typical row.
5. Explains the largest error made by the *city-held-out* XGBoost model on an
   unseen city (Moscow), to show what transfer failure looks like.
6. Writes tables, figures, a report and an executed-ready notebook payload.

Interpretation rules enforced in the report
-------------------------------------------
* SHAP explains the MODEL, not physical reality.
* Correlated predictors (NDVI-NDBI r = -0.79) split credit between features, so
  a small SHAP value does not prove a feature is physically unimportant.
* Linear Regression is explained in standardised space; its large, cancelling
  SHAP values are evidence of collinearity, not of huge physical effects.
* LST is land surface temperature, not air temperature.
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
import shap  # noqa: E402

warnings.filterwarnings("ignore")

try:  # executed as `python -m src.explainability`
    from .modeling import (
        CITY,
        COLORS,
        DISPLAY,
        FEATURES,
        FIGURES_DIR,
        ML_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        TARGET,
        apply_style,
        load_data,
        save,
        to_markdown,
    )
except ImportError:  # executed as `python src/explainability.py`
    from modeling import (
        CITY,
        COLORS,
        DISPLAY,
        FEATURES,
        FIGURES_DIR,
        ML_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        TARGET,
        apply_style,
        load_data,
        save,
        to_markdown,
    )

SEED = 42
GLOBAL_SAMPLE = 3000
COMPARE_SAMPLE = 600
HEATMAP_ROWS = 1000

PRIMARY_MODEL = "xgboost_random.joblib"
GROUP_MODEL = "xgboost_group.joblib"

REPORT_MD = REPORTS_DIR / "xai_report.md"
METADATA_JSON = ML_DIR / "shap_metadata.json"


# ---------------------------------------------------------------------------
# SHAP helpers
# ---------------------------------------------------------------------------
def _base_value(value) -> float:
    array = np.asarray(value).ravel()
    return float(array[0]) if array.size else 0.0


def explain_tree(pipeline, X_raw: pd.DataFrame):
    """SHAP values for a tree pipeline, evaluated after its imputer."""
    imputer = pipeline.named_steps["imputer"]
    model = pipeline.named_steps["model"]
    X_imputed = pd.DataFrame(
        imputer.transform(X_raw), columns=FEATURES, index=X_raw.index
    )
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X_imputed)
    if isinstance(values, list):
        values = values[0]
    return np.asarray(values), _base_value(explainer.expected_value), X_imputed, model


def explain_linear(pipeline, X_raw: pd.DataFrame):
    """SHAP values for the linear pipeline in its standardised feature space."""
    imputer = pipeline.named_steps["imputer"]
    scaler = pipeline.named_steps["scaler"]
    model = pipeline.named_steps["model"]
    X_scaled = scaler.transform(imputer.transform(X_raw))
    explainer = shap.LinearExplainer(model, X_scaled)
    values = explainer.shap_values(X_scaled)
    if isinstance(values, list):
        values = values[0]
    return np.asarray(values), _base_value(explainer.expected_value), X_scaled, model


def importance_table(values: np.ndarray) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "feature": FEATURES,
            "mean_abs_shap": np.abs(values).mean(axis=0),
            "mean_shap": values.mean(axis=0),
            "std_shap": values.std(axis=0),
        }
    )
    return table.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def additivity_error(values: np.ndarray, base: float, model, X) -> float:
    predicted = model.predict(X)
    reconstructed = values.sum(axis=1) + base
    return float(np.abs(reconstructed - predicted).max())


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def save_bar(importance: pd.DataFrame, filename: str) -> None:
    data = importance.sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.barh(data["feature"], data["mean_abs_shap"], color="#4c72b0", height=0.62)
    for i, value in enumerate(data["mean_abs_shap"]):
        ax.text(value, i, f"  {value:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, data["mean_abs_shap"].max() * 1.16)
    ax.set_xlabel("mean |SHAP value| (C)")
    ax.set_title("Global SHAP importance - XGBoost (random split)")
    save(fig, filename)


def save_beeswarm(values, X_imputed, filename: str) -> None:
    plt.figure(figsize=(9.2, 5.6))
    shap.summary_plot(
        values, X_imputed, show=False, max_display=len(FEATURES), plot_type="dot"
    )
    fig = plt.gcf()
    fig.suptitle("SHAP beeswarm - feature value vs contribution to LST",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(FIGURES_DIR / filename, bbox_inches="tight", dpi=150)
    plt.close(fig)


def save_bar_summary(values, X_imputed, filename: str) -> None:
    plt.figure(figsize=(8.6, 5))
    shap.summary_plot(
        values, X_imputed, show=False, max_display=len(FEATURES), plot_type="bar"
    )
    fig = plt.gcf()
    fig.savefig(FIGURES_DIR / filename, bbox_inches="tight", dpi=150)
    plt.close(fig)


def save_dependence_grid(values, X_imputed, top_features, filename: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, feature in zip(axes.ravel(), top_features):
        shap.dependence_plot(
            feature, values, X_imputed, interaction_index=None, ax=ax, show=False
        )
        ax.set_title(f"SHAP dependence - {feature}", fontsize=11, fontweight="bold")
    fig.suptitle(
        "How the four strongest features move the prediction",
        fontsize=14, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, filename)


def save_heatmap(values, base, X_imputed, filename: str) -> None:
    rows = min(HEATMAP_ROWS, len(X_imputed))
    explanation = shap.Explanation(
        values=values[:rows],
        base_values=base,
        data=X_imputed.iloc[:rows].to_numpy(),
        feature_names=FEATURES,
    )
    plt.figure(figsize=(10, 6.5))
    shap.plots.heatmap(explanation, max_display=len(FEATURES), show=False)
    fig = plt.gcf()
    fig.savefig(FIGURES_DIR / filename, bbox_inches="tight", dpi=150)
    plt.close(fig)


def save_importance_comparison(pivot: pd.DataFrame, filename: str) -> None:
    order = pivot["xgboost"].sort_values().index
    data = pivot.loc[order]
    y = np.arange(len(order))
    height = 0.26
    model_order = ["xgboost", "random_forest", "linear"]

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    for offset, model in zip([-height, 0, height], model_order):
        if model in data.columns:
            ax.barh(
                y + offset, data[model], height=height,
                color=COLORS.get(model, "#999999"), label=DISPLAY[model],
            )
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel("mean |SHAP value| (C)")
    ax.set_title("Global importance across models on one common sample")
    ax.legend(fontsize=8)
    save(fig, filename)


def save_waterfall(
    values, base, X_imputed, position: int, title: str, filename: str
) -> None:
    explanation = shap.Explanation(
        values=values[position],
        base_values=base,
        data=X_imputed.iloc[position].to_numpy(),
        feature_names=FEATURES,
    )
    shap.plots.waterfall(explanation, max_display=len(FEATURES), show=False)
    fig = plt.gcf()
    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(FIGURES_DIR / filename, bbox_inches="tight", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Case studies
# ---------------------------------------------------------------------------
def local_cases(df: pd.DataFrame) -> dict[str, int]:
    pipeline = joblib.load(MODELS_DIR / PRIMARY_MODEL)
    predictions = pipeline.predict(df[FEATURES])
    residuals = predictions - df[TARGET].to_numpy()
    return {
        "Hottest observed": int(df[TARGET].idxmax()),
        "Coldest observed": int(df[TARGET].idxmin()),
        "Largest absolute error": int(np.argmax(np.abs(residuals))),
        "Typical prediction": int(
            np.argmin(np.abs(predictions - np.median(predictions)))
        ),
    }


def explain_cases(df: pd.DataFrame) -> pd.DataFrame:
    pipeline = joblib.load(MODELS_DIR / PRIMARY_MODEL)
    cases = local_cases(df)
    positions = {
        "Hottest observed": "shap_05_waterfall_hottest.png",
        "Coldest observed": "shap_06_waterfall_coldest.png",
        "Largest absolute error": "shap_07_waterfall_largest_error.png",
        "Typical prediction": "shap_08_waterfall_typical.png",
    }

    records = []
    for case, row_index in cases.items():
        X_row = df.loc[[row_index], FEATURES]
        values, base, X_imputed, model = explain_tree(pipeline, X_row)
        predicted = float(model.predict(X_imputed)[0])
        observed = float(df.loc[row_index, TARGET])
        contributions = values[0]
        order = np.argsort(contributions)

        save_waterfall(
            values, base, X_imputed, 0,
            f"{case}: {df.loc[row_index, CITY]} "
            f"(observed {observed:.1f} C, predicted {predicted:.1f} C)",
            positions[case],
        )

        records.append(
            {
                "case": case,
                "city": df.loc[row_index, CITY],
                "observed_lst_c": observed,
                "predicted_lst_c": round(predicted, 3),
                "error_c": round(predicted - observed, 3),
                "base_value_c": round(base, 3),
                "top_positive_feature": FEATURES[order[-1]],
                "top_positive_shap": round(float(contributions[order[-1]]), 3),
                "top_negative_feature": FEATURES[order[0]],
                "top_negative_shap": round(float(contributions[order[0]]), 3),
            }
        )
    return pd.DataFrame(records)


def explain_unseen_city(df: pd.DataFrame) -> pd.DataFrame:
    """Largest error in the hardest city of the city-held-out model."""
    metadata = json.loads((ML_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    held_out = metadata["group_split"]["test_cities"]
    pipeline = joblib.load(MODELS_DIR / GROUP_MODEL)

    city_errors = pd.read_csv(ML_DIR / "city_errors_group.csv", index_col=0)
    hardest_city = str(city_errors["rmse"].idxmax())
    if hardest_city not in held_out:
        hardest_city = sorted(held_out)[0]

    held = df[df[CITY] == hardest_city].copy()
    predictions = pipeline.predict(held[FEATURES])
    errors = predictions - held[TARGET].to_numpy()
    local_position = int(np.argmax(np.abs(errors)))
    row_index = int(held.index[local_position])

    X_row = df.loc[[row_index], FEATURES]
    values, base, X_imputed, model = explain_tree(pipeline, X_row)
    predicted = float(model.predict(X_imputed)[0])
    observed = float(df.loc[row_index, TARGET])
    contributions = values[0]
    order = np.argsort(contributions)

    save_waterfall(
        values, base, X_imputed, 0,
        f"Unseen city {hardest_city}: "
        f"observed {observed:.1f} C, predicted {predicted:.1f} C",
        "shap_09_waterfall_unseen_city.png",
    )

    return pd.DataFrame(
        [
            {
                "case": f"Largest error in hardest held-out city ({hardest_city})",
                "city": hardest_city,
                "observed_lst_c": observed,
                "predicted_lst_c": round(predicted, 3),
                "error_c": round(predicted - observed, 3),
                "base_value_c": round(base, 3),
                "top_positive_feature": FEATURES[order[-1]],
                "top_positive_shap": round(float(contributions[order[-1]]), 3),
                "top_negative_feature": FEATURES[order[0]],
                "top_negative_shap": round(float(contributions[order[0]]), 3),
            }
        ]
    )


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def build_report(
    global_importance: pd.DataFrame,
    comparison: pd.DataFrame,
    pivot: pd.DataFrame,
    local: pd.DataFrame,
    unseen: pd.DataFrame,
    additivity: dict,
    rank_correlation: float,
) -> str:
    lines: list[str] = []
    add = lines.append

    add("# Explainable AI Report — Urban Heat AI\n")
    add("**Phase 6 output**\n")
    add("- Explained model: **XGBoost (random split)** — `models/saved_models/xgboost_random.joblib`")
    add("- Compared models: XGBoost, Random Forest, Linear Regression")
    add("- Global sample: 3,000 rows · comparison sample: 600 rows · seed 42")
    add("- Local explanations: hottest, coldest, largest error, typical row, and a held-out city\n")
    add("> SHAP explains **the model's behaviour**, not physical reality. "
        "Correlation is not causation and LST is not air temperature.\n")

    add("---\n")
    add("## 1. Global importance (XGBoost)\n")
    add("Mean absolute SHAP value = average size of a feature's contribution to "
        "the predicted LST in °C over the sample.\n")
    add(to_markdown(global_importance, columns=[
        "feature", "mean_abs_shap", "mean_shap", "std_shap"
    ]))
    add("")
    add(f"- Strongest feature: **{global_importance.iloc[0]['feature']}** "
        f"({global_importance.iloc[0]['mean_abs_shap']:.2f} C mean |SHAP|).")
    add(f"- Weakest feature: **{global_importance.iloc[-1]['feature']}** "
        f"({global_importance.iloc[-1]['mean_abs_shap']:.2f} C).")
    add("- `mean_shap` is the average signed contribution; positive pushes LST up, "
        "negative pushes it down. Mean |SHAP| is the magnitude used for ranking.\n")

    add("---\n")
    add("## 2. Cross-model robustness\n")
    add("Global importance on one common 600-row sample. If the ranking is stable "
        "across model families, the explanation is less likely to be an artefact "
        "of one algorithm.\n")
    add(to_markdown(comparison, columns=["model", "feature", "mean_abs_shap"]))
    add("")
    add(f"- Spearman rank correlation between XGBoost and Random Forest global "
        f"importance: **{rank_correlation:.2f}**.")
    add("- Linear Regression is explained in standardised space. Its SHAP values "
        "are large and cancel because NDVI, NDBI and MNDWI are strongly "
        "correlated; that is evidence of collinearity, not of huge physical "
        "effects. Its total explanatory power is also much lower (Phase 5 R2 "
        "0.37 random split).\n")

    add("---\n")
    add("## 3. Additivity check\n")
    add("SHAP values plus the base value must reconstruct the model prediction. "
        "A small maximum error confirms the explanation is faithful.\n")
    add("| Model | Max additivity error (°C) |")
    add("|---|---:|")
    for model_name, error in additivity.items():
        add(f"| {DISPLAY.get(model_name, model_name)} | {error:.2e} |")
    add("")

    add("---\n")
    add("## 4. Local explanations\n")
    add("Each waterfall starts at the model's base value and shows which features "
        "pushed one prediction up or down.\n")
    add(to_markdown(local, columns=[
        "case", "city", "observed_lst_c", "predicted_lst_c", "error_c",
        "top_positive_feature", "top_positive_shap",
        "top_negative_feature", "top_negative_shap",
    ]))
    add("")
    add("What the cases show:")
    for row in local.itertuples(index=False):
        add(f"- **{row.case} — {row.city}:** observed {row.observed_lst_c:.1f} C, "
            f"predicted {row.predicted_lst_c:.1f} C ({row.error_c:+.1f} C). "
            f"Largest upward driver: {row.top_positive_feature} "
            f"({row.top_positive_shap:+.2f} C); largest downward driver: "
            f"{row.top_negative_feature} ({row.top_negative_shap:+.2f} C).")
    hottest = local[local["case"] == "Hottest observed"].iloc[0]
    coldest = local[local["case"] == "Coldest observed"].iloc[0]
    largest = local[local["case"] == "Largest absolute error"].iloc[0]
    typical = local[local["case"] == "Typical prediction"].iloc[0]
    add("")
    add("Interpretation:")
    add(f"- The hottest observed row ({hottest.city}) is an extreme outlier; the "
        f"model shrinks it toward the training mean (error {hottest.error_c:+.1f} C).")
    add(f"- The coldest observed row ({coldest.city}) is a flagged sub-zero value, "
        f"most likely cloud contamination; the model cannot reproduce it.")
    add(f"- The largest error is {largest.city}, where the predictors resemble a "
        f"warm urban pixel but the observed LST is implausibly cold. This is the "
        f"data-quality failure described in Phase 3, not a feature-effect insight.")
    add(f"- The typical row ({typical.city}) is predicted within "
        f"{abs(typical.error_c):.1f} C, showing the model works for ordinary "
        f"within-city pixels.")
    add("")
    add("### Unseen-city case\n")
    add("The city-held-out model was asked to predict a city it never saw. This "
        "is the honest failure mode, not a typical within-city prediction.\n")
    add(to_markdown(unseen, columns=[
        "case", "city", "observed_lst_c", "predicted_lst_c", "error_c",
        "top_positive_feature", "top_positive_shap",
        "top_negative_feature", "top_negative_shap",
    ]))
    add("")
    unseen_row = unseen.iloc[0]
    add(f"- {unseen_row.city} has the largest per-city held-out error. The model "
        f"predicts {unseen_row.predicted_lst_c:.1f} C against an observed "
        f"{unseen_row.observed_lst_c:.1f} C ({unseen_row.error_c:+.1f} C); no "
        f"feature combination can recover a city climate regime absent from training.\n")

    add("---\n")
    add("## 5. How to read the dependence plots\n")
    add("- **NDBI:** higher built-up index generally increases predicted LST.")
    add("- **MNDWI:** wetter pixels generally reduce predicted LST.")
    add("- **Albedo:** the model associates brighter dry surfaces with higher LST; "
        "albedo is only one term in the surface energy balance.")
    add("- **DEM:** elevation relationships are city-dependent and should not be "
        "read as a universal lapse rate.")
    add("- **NDVI:** vegetation effects are modest and partly masked by water, "
        "soil and cloud contamination in this sample.\n")
    add("These are model associations. They do not prove that changing a surface "
        "will change its temperature by the SHAP amount.\n")

    add("---\n")
    add("## 6. Limitations\n")
    add("1. SHAP explains the fitted model, not the physical world.")
    add("2. Correlated predictors split credit; a low SHAP value can still hide a "
        "real physical role.")
    add("3. The linear model's standardised SHAP values are unstable under "
        "collinearity and should not be read as effect sizes.")
    add("4. The sample is observational and cross-sectional; no causal inference.")
    add("5. LST is land surface temperature, not air temperature.")
    add("6. The held-out city explanation illustrates transfer failure and should "
        "not be used as a general rule.\n")

    add("---\n")
    add("## 7. Saved artefacts\n")
    add("| Path | Content |")
    add("|---|---|")
    add("| `outputs/ml_results/shap_global_importance.csv` | Global XGBoost importance |")
    add("| `outputs/ml_results/shap_model_comparison.csv` | 3-model importance comparison |")
    add("| `outputs/ml_results/shap_local_cases.csv` | Local case-study values |")
    add("| `outputs/ml_results/shap_metadata.json` | Samples, additivity, rank correlation |")
    add("| `outputs/figures/shap_01_global_bar.png` | Global importance bar chart |")
    add("| `outputs/figures/shap_02_beeswarm.png` | Beeswarm summary |")
    add("| `outputs/figures/shap_03_dependence_grid.png` | Top-4 dependence plots |")
    add("| `outputs/figures/shap_04_importance_comparison.png` | Cross-model comparison |")
    add("| `outputs/figures/shap_05…09_waterfall_*.png` | Five local explanations |")
    add("| `outputs/figures/shap_10_heatmap.png` | SHAP heatmap |")
    add("| `outputs/reports/xai_report.md` | This report |\n")

    add("---\n")
    add("## 8. Reproduce\n")
    add("```powershell")
    add("# From the repository root")
    add(".\\.venv\\Scripts\\Activate.ps1")
    add("python -m src.explainability")
    add("```\n")
    add("Deterministic for seed 42.\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_all() -> dict[str, object]:
    for directory in (ML_DIR, FIGURES_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    apply_style()
    df = load_data()
    print(f"Rows: {len(df):,} | cities: {df[CITY].nunique()}")

    primary = joblib.load(MODELS_DIR / PRIMARY_MODEL)
    X_all = df[FEATURES]

    global_sample = X_all.sample(
        n=min(GLOBAL_SAMPLE, len(X_all)), random_state=SEED
    )
    print(f"Computing global SHAP on {len(global_sample):,} rows ...")
    started = time.perf_counter()
    values, base, X_imputed, model = explain_tree(primary, global_sample)
    print(f"  done in {time.perf_counter() - started:.1f}s")

    importance = importance_table(values)
    additivity = {
        "xgboost": additivity_error(values, base, model, X_imputed)
    }

    # Cross-model comparison on one common sample.
    compare_sample = X_all.sample(
        n=min(COMPARE_SAMPLE, len(X_all)), random_state=SEED + 1
    )
    comparison_records = []
    for kind, filename, fn in [
        ("xgboost", PRIMARY_MODEL, explain_tree),
        ("random_forest", "random_forest_random.joblib", explain_tree),
        ("linear", "linear_random.joblib", explain_linear),
    ]:
        print(f"Computing comparison SHAP for {DISPLAY[kind]} ...")
        pipeline = joblib.load(MODELS_DIR / filename)
        cmp_values, cmp_base, cmp_X, cmp_model = fn(pipeline, compare_sample)
        additivity[kind] = additivity_error(cmp_values, cmp_base, cmp_model, cmp_X)
        for feature, value in zip(FEATURES, np.abs(cmp_values).mean(axis=0)):
            comparison_records.append(
                {"model": kind, "feature": feature, "mean_abs_shap": float(value)}
            )

    comparison = pd.DataFrame(comparison_records)
    pivot = comparison.pivot(index="feature", columns="model", values="mean_abs_shap")
    rank_correlation = float(
        pivot["xgboost"].corr(pivot["random_forest"], method="spearman")
    )

    print("Building local explanations ...")
    local = explain_cases(df)
    unseen = explain_unseen_city(df)

    # Tables.
    importance.to_csv(ML_DIR / "shap_global_importance.csv", index=False,
                      encoding="utf-8")
    comparison.to_csv(ML_DIR / "shap_model_comparison.csv", index=False,
                      encoding="utf-8")
    local.to_csv(ML_DIR / "shap_local_cases.csv", index=False, encoding="utf-8")
    unseen.to_csv(ML_DIR / "shap_local_unseen_city.csv", index=False,
                  encoding="utf-8")

    # Figures.
    save_bar(importance, "shap_01_global_bar.png")
    save_beeswarm(values, X_imputed, "shap_02_beeswarm.png")
    save_dependence_grid(
        values, X_imputed, importance["feature"].head(4).tolist(),
        "shap_03_dependence_grid.png",
    )
    save_importance_comparison(pivot, "shap_04_importance_comparison.png")
    save_heatmap(values, base, X_imputed, "shap_10_heatmap.png")

    metadata = {
        "primary_model": PRIMARY_MODEL,
        "group_model": GROUP_MODEL,
        "global_sample_rows": int(len(global_sample)),
        "comparison_sample_rows": int(len(compare_sample)),
        "seed": SEED,
        "base_value_c": base,
        "additivity_max_error_c": additivity,
        "xgb_rf_rank_correlation": rank_correlation,
        "top_features": importance["feature"].head(4).tolist(),
        "explained_models": ["xgboost", "random_forest", "linear"],
    }
    METADATA_JSON.write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )

    report = build_report(
        importance, comparison, pivot, local, unseen, additivity, rank_correlation
    )
    REPORT_MD.write_text(report, encoding="utf-8")

    print("\nGlobal SHAP importance (XGBoost):")
    print(importance.round(3).to_string(index=False))
    print("\nTop features:", ", ".join(metadata["top_features"]))
    print(f"Additivity max error: {additivity['xgboost']:.2e} C")
    print(f"XGB vs RF importance rank correlation: {rank_correlation:.2f}")
    print(f"\nSaved report -> {REPORT_MD}")

    return {
        "data": df,
        "importance": importance,
        "comparison": comparison,
        "pivot": pivot,
        "local": local,
        "unseen": unseen,
        "metadata": metadata,
    }


def main() -> None:
    run_all()


if __name__ == "__main__":
    main()
