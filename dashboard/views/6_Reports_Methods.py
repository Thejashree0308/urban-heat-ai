"""Reports & Methods - pipeline, units, provenance, limitations and reports.

The Phase 9 Methods & limits page is preserved and extended with the
authoritative unit registry, a provenance registry summary, the deterministic
explanations / Ollama-disabled statement, and in-memory session
exports.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.components import config as cfg, data, ui  # noqa: E402
from dashboard.services import provenance as prov  # noqa: E402
from dashboard.services import units  # noqa: E402


def _unit_frame() -> pd.DataFrame:
    rows = units.unit_table()
    return pd.DataFrame(
        [
            {
                "Field": row["field"],
                "Long name": row["long_name"],
                "Authoritative unit": row["unit"],
                "Description": row["description"],
            }
            for row in rows
        ]
    )


def _provenance_table() -> pd.DataFrame:
    registry = prov.PROVENANCE_REGISTRY
    counts: dict[str, int] = {}
    examples: dict[str, list[str]] = {}
    for key, definition in registry.items():
        source = definition.source_type.value
        counts[source] = counts.get(source, 0) + 1
        examples.setdefault(source, [])
        if len(examples[source]) < 3:
            examples[source].append(key)
    return pd.DataFrame(
        [
            {
                "Source type": source,
                "Registered fields": count,
                "Example fields": ", ".join(examples[source]),
            }
            for source, count in sorted(counts.items())
        ]
    )


def main() -> None:
    ui.setup_page("Reports & Methods")
    integration = data.load_integration_metadata()
    model_meta = data.load_model_metadata()
    shap_meta = data.load_shap_metadata()
    prediction_summary = data.load_prediction_summary()

    ui.page_header('Reports & Methods', 'Data sources, model validation, limitations and downloads.')

    ui.kpis(
        [
            {"label": "Raw observations", "value": "85,575", "note": "30 city CSVs, 9 fields", "tone": "accent"},
            {"label": "Modelled rows", "value": f"{model_meta['rows']:,}", "note": "Rows with a valid LST target"},
            {"label": "Predictors", "value": "7", "note": "City is a grouping key, never a feature"},
            {"label": "Validation", "value": "5-fold", "note": "GroupKFold over whole cities", "tone": "teal"},
            {"label": "Seed", "value": "42", "note": "All splits and models"},
        ]
    )

    tab_pipeline, tab_eval, tab_limits, tab_reproduce = st.tabs(
        ["Pipeline", "Evaluation design", "Limitations", "Reproduce"]
    )

    with tab_pipeline:
        ui.section("Data provenance")
        st.markdown(
            "**Global Drivers of Urban Thermal Environments** - 30 city tables generated "
            "in Google Earth Engine from Landsat 8/9 Collection 2 Level-2, SRTM and GHSL "
            "P2023A. DOI: [10.5281/zenodo.19450931](https://zenodo.org/records/19450931).\n\n"
            "The raw files are opened read-only. They contain **no latitude/longitude "
            "fields**, which is why every map in this project is city-level."
        )

        ui.section('Data cleaning', '')
        cleaning = pd.DataFrame(
            [
                ("Pop_Density = -200", "GHSL no-data sentinel → NaN + `Pop_Density_missing` flag", "Sentinel is not a population value"),
                ("LST ≤ -50 °C", "Landsat fill → NaN + `LST_fill` flag", "Physically impossible for these summer composites"),
                ("Albedo outside [0, 1]", "Clip to [0, 1] + audit flag", "Non-physical reflectance"),
                ("Exact duplicate rows", "Flagged, never silently dropped", "Preserve auditability; sensitivity checked"),
                ("Sub-zero LST", "Kept + `LST_below_zero` flag", "Plausible cold-season surfaces"),
                ("Built_Fraction", "Raw GHSL m² per cell kept; ratio added", "Avoids misreading a 0-10,000 encoding as 0-1"),
                ("Missing feature values", "Imputed inside the model pipeline", "No test information leaks into imputation"),
            ],
            columns=["Issue", "Treatment", "Reason"],
        )
        st.dataframe(cleaning, hide_index=True, use_container_width=True)
        ui.caption(
            "Quality flags are never used as predictors. Imputation is a median "
            "`SimpleImputer` fitted only on training rows inside each scikit-learn "
            "pipeline; the linear model also scales inside the pipeline."
        )

        ui.section('Authoritative units')
        st.dataframe(_unit_frame(), hide_index=True, use_container_width=True)
        ui.note(
            "<strong>LST is land surface temperature in °C, not air temperature.</strong> "
            "Pop_Density is a GHSL population count per 100 m cell (not persons/km²), and "
            "Built_Fraction is built surface area in m² per 100 m cell (not a 0–1 fraction). "
            "The derived Built_Fraction_ratio archive field is a readability aid only and "
            "is not a model predictor.",
            teal=True,
        )

        ui.section("Models")
        st.markdown(
            "- **Dummy mean**: baseline.\n"
            "- **Linear regression**: interpretable reference, scaled features.\n"
            "- **Random forest**: constrained (`min_samples_leaf=10`, `max_depth=30`) so the "
            "artefact stays small.\n"
            "- **XGBoost**: histogram tree method; the selected transfer model.\n\n"
            "The target is `LST` in °C. `City` is used only to build groups and is never a "
            "feature, so the model cannot memorise city identity."
        )

        ui.section('SHAP and mapping', '')
        st.markdown(
            f"- **SHAP**: TreeExplainer for tree models, LinearExplainer for the linear "
            f"reference; additivity checked to {shap_meta['additivity_max_error_c']['xgboost']:.1e} °C.\n"
            "- **Global SHAP sample**: 3,000 rows for the primary XGBoost; 600 rows for the "
            "three-model comparison; 250 rows per city for the Phase 8 city layer.\n"
            "- **GIS**: Natural Earth city centres and 110m country outlines (public domain). "
            "No boundaries or pixel locations were fabricated.\n"
            "- **Join**: Phase 8 merges honest GroupKFold errors, per-city SHAP and city points "
            f"into one 30-row layer; QGIS project built: "
            f"{'yes' if integration.get('qgis_project') else 'no'}.\n"
            "- **Ollama disabled**: deterministic-only explanations (Phase 10.4G Decision D)."
        )

        ui.figure(cfg.FIGURES["correlation_heatmap"], "Phase 4 pooled correlation heatmap")
        ui.caption(
            "Pooled correlations mix within-city and between-city variation. Phase 4 "
            "reports them separately; treating the pooled value as a within-city effect "
            "would be a statistical error."
        )

    with tab_eval:
        ui.section("Two questions, two designs")
        evaluation = pd.DataFrame(
            [
                (
                    "Random 80/20",
                    f"{model_meta['random_split']['train_rows']:,} train / "
                    f"{model_meta['random_split']['test_rows']:,} test",
                    "Interpolation within known cities",
                ),
                (
                    "5-fold GroupKFold",
                    "6 whole cities held out per fold; every city scored once",
                    "Transfer to unseen cities (honest headline)",
                ),
                (
                    "Single 24/6 group split",
                    f"{model_meta['group_split']['train_rows']:,} train / "
                    f"{model_meta['group_split']['test_rows']:,} test",
                    "Produces the saved transfer pipeline",
                ),
            ],
            columns=["Design", "Split", "Question answered"],
        )
        st.dataframe(evaluation, hide_index=True, use_container_width=True)

        st.markdown(
            "City identity explains about **68.9%** of LST variance (Phase 4, η²). That is "
            "why a random split flatters the model: it has already seen each city's "
            "thermal level. The GroupKFold score is the number to quote for a new city."
        )
        ui.note(
            f"Headline transfer score: XGBoost RMSE "
            f"{model_meta['transfer_group_cv_rmse_mean']:.2f} ± "
            f"{model_meta['transfer_group_cv_rmse_std']:.2f} °C across folds. The "
            "between-algorithm gap (~0.38 °C) is smaller than the fold-to-fold SD, so the "
            "ranking is not stable and is not over-claimed."
        )

        ui.section("Metrics used")
        st.markdown(
            "- **RMSE / MAE** in °C, computed on held-out rows.\n"
            "- **R²** for the pooled holdout; within-city R² is kept as a diagnostic only.\n"
            "- **Bias** = mean(prediction − observation), reported with a sign.\n"
            "- **Coverage** = share of rows within ±2 °C and ±5 °C.\n"
            "- **Calibration** on 30 city means: Pearson r, Spearman ρ, OLS slope, MAE.\n"
            "- **Moran's I** on city bias with k = 4 nearest neighbours and 999 permutations."
        )

        ui.section("Provenance of the model products")
        st.markdown(
            "| Product | Source | Answers |\n"
            "|---|---|---|\n"
            "| City errors | 5-fold GroupKFold OOF predictions | How wrong is an unseen-city prediction? |\n"
            "| City drivers | Saved `xgboost_group.joblib` (24-city fit) static SHAP | How does the saved model use features? |\n"
            "| Direct predictions | Saved `PredictionEngine` pipeline on supplied city-level inputs | What does the saved model predict for these inputs? |\n\n"
            "They are complementary and must never be merged or relabelled as one another. "
            "The dashboard labels them separately rather than pretending they come from one "
            "model. The deterministic explanation layer is `AIInsightsEngine` only; Ollama "
            "LLM narratives are disabled and outside the user-facing path."
        )
        ui.provenance_block("direct_xgboost_group_citymean_c")
        ui.provenance_block("oof_pred_mean_c")

        with st.expander("Source definitions"):
            ui.section(
                "Provenance registry coverage",
                "Every displayed prediction, evaluation, SHAP, explanation and GIS field maps to one source type.",
            )
            st.dataframe(_provenance_table(), hide_index=True, use_container_width=True)
            ui.caption(
                "Source types: observed, direct_prediction, oof_prediction, saved_metric, "
                "static_shap, dynamic_shap, deterministic_ai_explanation, gis_value, "
                "reference_cohort, data_quality_flag, dataset_metadata. "
                + prov.DIRECT_VS_OOF_CAVEAT
            )
        ui.caption(
            "Reference cohort context: 30 cities (24 in-sample + 6 unseen), relative-only "
            "comparison; the saved-pipeline check artifact stores both direct and OOF "
            "columns separately: " + ", ".join(
                [
                    str(prediction_summary.get("primary_prediction_source", "unknown")),
                ]
            ) + "."
        )

    with tab_limits:
        ui.section("What this project does not claim")
        ui.note(
            "**No causal claims.** SHAP explains the fitted model. A positive NDBI "
            "contribution does not mean adding built surface would raise LST by that "
            "amount. The data are observational and cross-sectional."
        )
        st.markdown(
            "1. **City-level only.** Raw rows have no coordinates, so no pixel or "
            "neighbourhood map is possible. City centroids are not the true sample extent, "
            "and the ecological fallacy applies.\n"
            "2. **LST is not air temperature.** It is the radiative temperature of the "
            "surface, not the air people breathe.\n"
            "3. **One composite per city.** The analysis describes a seasonal snapshot, "
            "not a time series or a real-time monitor.\n"
            "4. **London is a data-quality outlier.** Mean LST near 5 °C points to cloud "
            "contamination; it dominates the bias ranking and the Moran statistic. The "
            "without-London sensitivity is reported.\n"
            "5. **Unequal samples.** Seoul has 410 pixels versus about 3,000 for most "
            "cities, so its metrics are less stable.\n"
            "6. **Transfer model provenance.** The saved transfer pipeline saw 24 of 30 "
            "cities; the six unseen cities are Istanbul, Jakarta, Manila, Moscow, Riyadh "
            "and Sydney. GroupKFold errors are computed fold by fold, not by that pipeline.\n"
            "7. **Spatial statistics are exploratory.** Thirty non-independent centroids "
            "with k = 4 neighbours cannot establish a spatial process.\n"
            "8. **City selection is not random.** The 30 cities are a curated global sample, "
            "not a probability sample of world cities.\n"
            "9. **SHAP is sample-dependent.** City-level values come from up to 250 rows per "
            "city, so small differences in rank should not be over-read.\n"
            "10. **No risk classes.** The project does not invent heat-risk thresholds or "
            "official classifications; it reports continuous LST and model error.\n"
            "11. **Cohort context is relative only.** The 30-city cohort (24 in-sample, "
            "6 unseen) is not a global benchmark or safety standard."
        )

        ui.section("Known practical failure modes")
        st.markdown(
            "- **Range compression.** The calibration slope is "
            f"{integration['calibration']['slope']:.2f}: the transfer model pulls city means "
            "toward the global mean, so the hottest cities are under-predicted and cold "
            "outliers are over-predicted.\n"
            "- **Driver disagreements.** The two models disagree on the top feature in 4 of "
            "30 cities, and those calls are close.\n"
            "- **Negative within-city R².** When a city mean is displaced, within-city R² "
            "can be strongly negative even if the spatial pattern is partly captured."
        )

        with st.expander("How explanations are generated"):
            ui.section("Deterministic explanations and LLM policy")
            ui.note(prov.OLLAMA_DISABLED_STATEMENT, teal=True)
            st.markdown(
                "Static SHAP on this dashboard comes from the saved Phase 6/8 archive. Current "
                "dynamic explanations use `ShapInferenceEngine` for model attributions and "
                "`AIInsightsEngine` for deterministic summaries and recommendations. No "
                "external LLM narrative is requested, displayed, or health-checked."
            )

    with tab_reproduce:
        ui.section("Rebuild from raw data")
        st.code(
            "# From the repository root\n"
            ".\\\\.venv\\\\Scripts\\\\Activate.ps1\n"
            "python -m src.data_loader\n"
            "python -m src.data_quality\n"
            "python -m src.feature_analysis\n"
            "python -m src.modeling\n"
            "python -m src.explainability\n"
            "python -m src.geospatial\n"
            "python -m src.integration",
            language="powershell",
        )
        ui.caption(
            "Python 3.10.11 with the pinned requirements.txt. QGIS 3.44.15 is optional "
            "for the .qgz project (qgis/projects/urban_heat_final.qgz); the GeoPackage "
            "works without it."
        )

        ui.section("Run this dashboard")
        st.code(
            "# From the repository root\n"
            ".\\\\.venv\\\\Scripts\\\\Activate.ps1\n"
            "streamlit run dashboard/app.py",
            language="powershell",
        )
        ui.caption(
            "The app reads cached exports only; it never retrains. Use the sidebar to move "
            "between the seven pages, or open a city directly with ?city=London."
        )

        ui.section("Reports")
        columns = st.columns(4)
        reports = [
            ("ML report", cfg.ML_REPORT, "ml_report.md"),
            ("XAI report", cfg.XAI_REPORT, "xai_report.md"),
            ("GIS report", cfg.GIS_REPORT, "geospatial_report.md"),
            ("Integration report", cfg.INTEGRATION_REPORT, "integration_report.md"),
        ]
        for column, (label, path, filename) in zip(columns, reports):
            with column:
                if path.exists():
                    st.download_button(
                        label,
                        path.read_bytes(),
                        file_name=filename,
                        mime="text/markdown",
                        use_container_width=True,
                    )
                else:
                    st.button(label, disabled=True, use_container_width=True)

        from dashboard.components.release import downloads, gallery
        ui.section("Session result downloads")
        downloads()
        gallery(ROOT)

    ui.footer()


main()
