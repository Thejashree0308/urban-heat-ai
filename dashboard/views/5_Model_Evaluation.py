"""Model Evaluation - saved random-split, GroupKFold and city-level OOF evidence.

The Phase 9 Model performance page is preserved.  Every number here is a saved
evaluation metric or GroupKFold out-of-fold summary; no direct saved-pipeline
prediction is performed on this page.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.components import charts, config as cfg, data, ui  # noqa: E402
from dashboard.services import provenance as prov  # noqa: E402


def _metric_table(metrics: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Model": metrics["model"].map(cfg.MODEL_LABELS).fillna(metrics["model"]),
            "RMSE (°C)": metrics["rmse"].round(2),
            "MAE (°C)": metrics["mae"].round(2),
            "R²": metrics["r2"].round(3),
            "Bias (°C)": metrics["bias"].round(2),
            "Median AE (°C)": metrics["medae"].round(2),
            "Within ±2 °C (%)": (metrics["within_2c"] * 100).round(1),
            "Within ±5 °C (%)": (metrics["within_5c"] * 100).round(1),
        }
    )


def _group_table(summary: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Model": summary["model"].map(cfg.MODEL_LABELS).fillna(summary["model"]),
            "RMSE mean ± SD (°C)": [
                f"{mean:.2f} ± {std:.2f}"
                for mean, std in zip(summary["rmse_mean"], summary["rmse_std"])
            ],
            "MAE mean (°C)": summary["mae_mean"].round(2),
            "R² mean": summary["r2_mean"].round(3),
            "Bias mean (°C)": summary["bias_mean"].round(2),
            "Within ±2 °C (%)": (summary["within_2c_mean"] * 100).round(1),
            "Within ±5 °C (%)": (summary["within_5c_mean"] * 100).round(1),
        }
    )


def main() -> None:
    ui.setup_page("Model Evaluation")
    problems = data.preflight()
    if problems:
        ui.error_state(
            "Required exports are missing.",
            "Run the listed remediation commands from the project root, then reload.",
            problems,
        )
        st.stop()

    cities = data.load_cities()
    integration = data.load_integration_metadata()
    model_meta = data.load_model_metadata()
    random_metrics = data.load_model_comparison("random")
    group_split = data.load_model_comparison("group")
    folds = data.load_folds()
    summary = data.load_group_summary()
    calibration = integration["calibration"]

    ui.page_header("Model Evaluation")

    ui.kpis(
        [
            {
                "label": "Random-split best",
                "value": f"{cfg.RANDOM_BEST_RMSE:.2f} °C",
                "note": f"{cfg.RANDOM_BEST}, 80/20 within cities",
            },
            {
                "label": "Unseen-city best",
                "value": f"{model_meta['transfer_group_cv_rmse_mean']:.2f} °C",
                "note": f"XGBoost, 5-fold GroupKFold ±{model_meta['transfer_group_cv_rmse_std']:.2f}",
                "tone": "teal",
            },
            {
                "label": "City-mean MAE",
                "value": f"{calibration['city_mean_mae']:.2f} °C",
                "note": "30 cities, out-of-fold means",
                "tone": "accent",
            },
            {
                "label": "City-mean correlation",
                "value": f"r = {calibration['pearson_r']:.2f}",
                "note": f"ρ = {calibration['spearman_rho']:.2f}",
            },
            {
                "label": "Worst city bias",
                "value": f"{calibration['max_abs_bias']:.1f} °C",
                "note": calibration["max_abs_bias_city"],
                "tone": "warn",
            },
        ]
    )


    tab_random, tab_group, tab_city = st.tabs(
        ["Random 80/20", "Unseen cities (GroupKFold)", "City-level errors"]
    )

    with tab_random:
        ui.section('Within-city holdout')
        st.dataframe(_metric_table(random_metrics), hide_index=True, use_container_width=True)
        left, right = st.columns(2, gap="large")
        with left:
            st.altair_chart(
                charts.model_metric_bars(random_metrics, "rmse", "RMSE (°C)"),
                use_container_width=True,
            )
        with right:
            st.altair_chart(charts.coverage_bars(random_metrics), use_container_width=True)
        left, right = st.columns(2, gap="large")
        with left:
            ui.figure(cfg.FIGURES['pred_random'])
        with right:
            ui.figure(cfg.FIGURES['residuals_random'])

    with tab_group:
        ui.section(
            "Unseen-city validation",
        )
        st.dataframe(_group_table(summary), hide_index=True, use_container_width=True)
        left, right = st.columns([1.3, 1.0], gap="large")
        with left:
            st.altair_chart(charts.fold_dotplot(folds), use_container_width=True)
        with right:
            ui.figure(cfg.FIGURES['groupkfold'])
        with st.expander("Single 24/6 group holdout (descriptive only)"):
            st.dataframe(_metric_table(group_split), hide_index=True, use_container_width=True)
        ui.figure(cfg.FIGURES['pred_group'])

    with tab_city:
        ui.section(
            "Where the transfer model is biased",
        )
        left, right = st.columns([1.0, 1.15], gap="large")
        with left:
            st.altair_chart(charts.bias_bars(cities, top=12), use_container_width=True)
        with right:
            st.altair_chart(
                charts.calibration_scatter(cities, calibration),
                use_container_width=True,
            )
        st.metric("Calibration slope", f"{calibration['slope']:.2f}")

        ui.section('Errors by city')
        leaderboard = cities[
            [
                "City",
                "n",
                "lst_mean",
                "pred_mean",
                "bias_c",
                "mae_c",
                "rmse_c",
                "r2_c",
                "driver_transfer",
                "model_seen_city",
            ]
        ].copy()
        leaderboard.columns = [
            "City",
            "Pixels",
            "Observed mean (°C)",
            "OOF predicted mean (°C)",
            "Bias (°C)",
            "MAE (°C)",
            "RMSE (°C)",
            "Within-city R²",
            "Dominant driver",
            "Seen in transfer training",
        ]
        st.dataframe(
            leaderboard.round(3),
            hide_index=True,
            use_container_width=True,
            height=430,
            column_config={
                "Within-city R²": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        left, right = st.columns(2, gap="large")
        with left:
            calibration_frame = pd.DataFrame(
                [
                    {
                        "sample": "All 30 cities",
                        "Pearson r": calibration["pearson_r"],
                        "slope": calibration["slope"],
                        "city-mean MAE (°C)": calibration["city_mean_mae"],
                    },
                    {
                        "sample": "Without London",
                        "Pearson r": calibration["without_london"]["pearson_r"],
                        "slope": calibration["without_london"]["slope"],
                        "city-mean MAE (°C)": calibration["without_london"]["city_mean_mae"],
                    },
                ]
            )
            st.dataframe(calibration_frame.round(3), hide_index=True, use_container_width=True)
        with right:
            ui.figure(cfg.FIGURES['city_errors_group'])

        from dashboard.components.release import direct_table
        ui.section('Direct session differences')
        snapshot = st.session_state.get("cmp_result")
        if snapshot:
            st.dataframe(direct_table(snapshot), hide_index=True, use_container_width=True)
        else:
            st.info("Generate a City Comparison to inspect direct predictions alongside their observed city means.")



main()
