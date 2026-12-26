"""Overview - verified project metrics, dataset schema and model products.

Canonical Phase 10.5C page.  Every headline number is read from the read-only
service layer (saved artifacts, metadata and cleaned data); no statistic is
hardcoded.  No model is trained, no SHAP value is recomputed, no direct
prediction is run here, and no file is written.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.components import charts, config as cfg, data, maps, ui  # noqa: E402
from dashboard.services import config as svc_config  # noqa: E402
from dashboard.services import prediction_service  # noqa: E402
from dashboard.services import provenance as prov  # noqa: E402
from dashboard.services import units  # noqa: E402

MAP_FIELDS = {
    "Mean LST (°C)": ("lst_mean", False),
    "LST anomaly vs the 30-city mean (°C)": ("lst_anomaly", True),
    "OOF prediction bias (°C)": ("bias_c", True),
    "Within-city OOF RMSE (°C)": ("rmse_c", False),
}

QUALITY_FLAG_LABELS = {
    "Pop_Density_missing": "Pop_Density = -200 (GHSL no-data sentinel)",
    "LST_fill": "LST ≤ -50 °C (Landsat fill)",
    "LST_below_zero": "Sub-zero LST retained",
    "Albedo_out_of_range": "Albedo outside [0, 1]",
    "is_exact_duplicate": "Exact duplicate rows",
}

QUALITY_TREATMENTS = {
    "Pop_Density_missing": (
        "Converted to missing and flagged `Pop_Density_missing`; median-imputed "
        "inside each saved pipeline. Never treated as a population value."
    ),
    "LST_fill": (
        "Converted to missing and flagged `LST_fill`; excluded from the modelled "
        "target (not a predictor)."
    ),
    "LST_below_zero": (
        "Kept as plausible cold-season surface temperature and flagged "
        "`LST_below_zero`."
    ),
    "Albedo_out_of_range": (
        "Clipped to the physical [0, 1] reflectance range and flagged "
        "`Albedo_out_of_range`."
    ),
    "is_exact_duplicate": (
        "Flagged `is_exact_duplicate`; never silently dropped."
    ),
}


def _feature_table(cleaned: pd.DataFrame, model_features: list[str]) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for field in ("LST", *model_features):
        definition = units.get_unit_definition(field)
        missing = int(cleaned[field].isna().sum()) if field in cleaned.columns else 0
        missing_pct = (missing / len(cleaned) * 100.0) if len(cleaned) else 0.0
        rows.append(
            {
                "Field": field,
                "Role": "Target (never a model input)" if field == "LST" else "Predictor",
                "Description": definition.description,
                "Authoritative unit": definition.unit,
                "Missing rows (cleaned)": f"{missing:,}",
                "Missing %": f"{missing_pct:.2f}%",
            }
        )
    return pd.DataFrame(rows)


def _quality_table(cleaned: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column, label in QUALITY_FLAG_LABELS.items():
        count = int(pd.to_numeric(cleaned[column], errors="coerce").fillna(0).sum())
        rows.append(
            {
                "Issue": label,
                "Rows in cleaned table": f"{count:,}",
                "Treatment and audit flag": QUALITY_TREATMENTS[column],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ui.setup_page("Overview")
    problems = data.preflight()
    if problems:
        ui.error_state(
            "The dashboard cannot start because required exports are missing.",
            "Run the listed remediation commands from the project root, then reload.",
            problems,
        )
        st.stop()

    cities = data.load_cities()
    cleaned = data.load_cleaned_data()
    integration = data.load_integration_metadata()
    model_meta = data.load_model_metadata()
    random_metrics = data.load_model_comparison("random")
    group_summary = data.load_group_summary()
    calibration = integration["calibration"]
    model_features = list(model_meta["features"])

    try:
        catalog = prediction_service.model_catalog()
        recommended_key = str(catalog["recommended_model"])
        random_best_key = prediction_service.resolve_model(
            str(model_meta["random_best_model"])
        )
        display_names = dict(catalog["model_display_names"])
        catalog_error = ""
    except Exception as exc:  # noqa: BLE001 - displayed as an explicit error state
        catalog = None
        recommended_key = ""
        random_best_key = ""
        display_names = {}
        catalog_error = str(exc)

    city_count = int(len(cities))
    country_count = int(cities["country"].nunique())
    total_rows = int(integration["rows"])
    modelled_rows = int(model_meta["rows"])
    predictor_count = int(len(model_features))
    cleaned_rows = int(len(cleaned))
    selected_transfer_meta = str(model_meta["selected_transfer_model"])
    random_best_meta = str(model_meta["random_best_model"])
    transfer_mean = float(model_meta["transfer_group_cv_rmse_mean"])
    transfer_std = float(model_meta["transfer_group_cv_rmse_std"])

    random_best_row = random_metrics.loc[
        random_metrics["model"].astype(str) == random_best_meta
    ]
    if random_best_row.empty:
        ui.error_state(
            "Saved random-split metrics do not contain the model named in metadata.",
            f"model_metadata.json names {random_best_meta!r}, but the comparison table does not include it.",
            [f"Available model rows: {sorted(random_metrics['model'].astype(str).unique())}"],
        )
        st.stop()
    random_best_rmse = float(random_best_row.iloc[0]["rmse"])
    random_best_n = int(random_best_row.iloc[0]["n"])
    random_best_label = cfg.MODEL_LABELS.get(random_best_meta, random_best_meta)

    if catalog is not None:
        available_models = list(catalog["available_models"])
        cohort = catalog["cohort"]
        selected_display = display_names.get(recommended_key, recommended_key)
        selected_short = selected_display.split(" (")[0]
    else:
        available_models = [str(name) for name in model_meta.get("models_saved", [])]
        test_cities = list(model_meta.get("group_split", {}).get("test_cities", []))
        cohort = {
            "in_sample_cities": int(city_count - len(test_cities)),
            "unseen_cities": len(test_cities),
            "unseen_city_names": test_cities,
        }
        selected_display = selected_transfer_meta
        selected_short = selected_transfer_meta

    in_sample_cities = int(cohort["in_sample_cities"])
    unseen_cities = int(cohort["unseen_cities"])
    unseen_names = list(cohort.get("unseen_city_names", []))





    ordered_group = group_summary.sort_values("rmse_mean").reset_index(drop=True)
    fold_sd = float(ordered_group.iloc[0]["rmse_std"]) if len(ordered_group) else transfer_std
    next_gap = (
        float(ordered_group.iloc[1]["rmse_mean"] - ordered_group.iloc[0]["rmse_mean"])
        if len(ordered_group) >= 2
        else float("nan")
    )



    ui.page_header("Urban Heat AI")

    kpi_items = [
        {
            "label": "Cities",
            "value": f"{city_count}",
            "note": (
                f"{country_count} countries · {in_sample_cities} in-sample + "
                f"{unseen_cities} unseen in the transfer cohort"
            ),
            "tone": "accent",
        },
        {
            "label": "Modelled surface samples",
            "value": f"{total_rows:,}",
            "note": (
                f"{modelled_rows:,} rows with a valid LST target · "
                f"{cleaned_rows:,} cleaned rows"
            ),
        },
        {
            "label": "Environmental predictors",
            "value": f"{predictor_count}",
            "note": "City is a grouping key, never a predictor",
        },
        {
            "label": "Selected unseen-city model",
            "value": selected_short,
            "note": "Tested on held-out cities" if recommended_key else "Model list unavailable",
            "tone": "navy",
        },
        {
            "label": "Available saved models",
            "value": f"{len(available_models)}",
            "note": "Available for city predictions",
        },
        {
            "label": "Unseen-city RMSE",
            "value": f"{transfer_mean:.2f} °C",
            "note": f"5-fold GroupKFold · ±{transfer_std:.2f} °C across folds",
            "tone": "teal",
        },
    ]
    ui.kpis(kpi_items)

    ui.section("Model performance")
    performance_table = pd.DataFrame(
        [
            {
                "Product / design": "GroupKFold unseen-city validation",
                "Question answered": "Transfer to cities the model has never seen (headline)",
                "Evidence / scope": (
                    "5-fold GroupKFold holding out whole cities; each city is scored once "
                    "as out-of-fold prediction"
                ),
                "Value from artifacts": (
                    f"XGBoost RMSE {transfer_mean:.2f} ± {transfer_std:.2f} °C"
                ),
            },
            {
                "Product / design": "Random 80/20 holdout",
                "Question answered": "Interpolation inside cities already seen in training",
                "Evidence / scope": (
                    f"{random_best_n:,} held-out rows from the same 30 cities"
                ),
                "Value from artifacts": (
                    f"{random_best_label} RMSE {random_best_rmse:.2f} °C"
                ),
            },
            {
                "Product / design": "City-level OOF summary",
                "Question answered": "How closely OOF city means track observed city means",
                "Evidence / scope": (
                    f"{city_count} observed vs OOF-predicted city means from the GroupKFold run"
                ),
                "Value from artifacts": (
                    f"MAE {calibration['city_mean_mae']:.2f} °C · Pearson r = "
                    f"{calibration['pearson_r']:.2f}"
                ),
            },
            {
                "Product / design": "Direct saved-pipeline prediction",
                "Question answered": "What does a saved pipeline predict for submitted city-level inputs?",
                "Evidence / scope": (
                    "One saved-pipeline call per submitted row in City Explorer; not an "
                    "evaluation metric and never relabelled as OOF"
                ),
                "Value from artifacts": (
                    f"Available in City Explorer; default model {recommended_key or selected_transfer_meta}"
                ),
            },
        ]
    )
    st.dataframe(performance_table, hide_index=True, use_container_width=True)
    st.altair_chart(
        charts.design_rmse_bars(random_metrics, group_summary, height=340),
        use_container_width=True,
    )
    if catalog is None:
        ui.error_state(
            "Saved model catalog unavailable",
            "The prediction service could not load saved model metadata or files.",
            [catalog_error],
        )

    ui.section(
        f"The {city_count}-city thermal map",
        "City centroids only - the source table has no pixel coordinates, so no finer map is possible.",
    )
    left, right = st.columns([1.75, 1.0], gap="large")
    with left:
        choice = st.selectbox(
            "Colour cities by",
            list(MAP_FIELDS),
            index=1,
            key="overview_map_field",
        )
        field, diverging = MAP_FIELDS[choice]
        st.pydeck_chart(
            maps.city_map(
                cities,
                field=field,
                label=choice.replace(" (°C)", ""),
                diverging=diverging,
            ),
            use_container_width=True,
        )
        if diverging:
            limit = float(cities[field].abs().max())
            ui.color_legend(
                f"{-limit:+.0f} °C",
                f"{limit:+.0f} °C",
                ["#2166ac", "#92c5de", "#f7f7f7", "#f4a582", "#b2182b"],
            )
        else:
            ui.color_legend(
                f"{cities[field].min():.1f} °C",
                f"{cities[field].max():.1f} °C",
                ["#fff5eb", "#fdd0a2", "#fd8d3c", "#d94801", "#7f2704"]
                if field == "lst_mean"
                else ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"],
            )

    with right:
        st.altair_chart(charts.driver_counts(cities, height=250), use_container_width=True)

    ui.section("Thermal range")
    st.altair_chart(charts.anomaly_bars(cities, height=520), use_container_width=True)

    ui.section('Explore', '')
    ui.page_links(
        [
            (
                "views/1_City_Explorer.py",
                "City Explorer",
                "Search one city: OOF errors, static SHAP, feature profile and direct saved-pipeline prediction",
            ),
            (
                "views/2_AI_Explainability.py",
                "AI Explainability",
                "Dynamic SHAP, deterministic AI insights and the static SHAP archive",
            ),
            (
                "views/3_City_Comparison.py",
                "City Comparison",
                "Compare 2-6 cities with one saved model: direct predictions, dynamic SHAP, deterministic insights and exports",
            ),
            (
                "views/4_GIS_Explorer.py",
                "GIS Explorer",
                "City-point map, spatial diagnostics, GIS downloads",
            ),
        ]
    )
    ui.page_links(
        [
            (
                "views/5_Model_Evaluation.py",
                "Model Evaluation",
                "Random, unseen-city and city-level OOF errors",
            ),
        ]
    )



main()
