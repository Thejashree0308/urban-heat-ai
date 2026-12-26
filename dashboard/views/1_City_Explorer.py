"""City Explorer - one city at a time: static OOF evidence and direct prediction.

The Phase 9 static evaluation view is preserved: observed LST, GroupKFold OOF
errors, static SHAP and feature profile.  Phase 10.5C adds a searchable city
selector and a direct saved-pipeline prediction workflow.  Direct predictions
call the existing read-only ``PredictionEngine`` through ``prediction_service``;
they are never mixed with GroupKFold OOF evaluation outputs, LST is never a
model input, and invalid values are rejected rather than silently replaced.
"""

from __future__ import annotations

import html
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.components import charts, config as cfg, data, ui  # noqa: E402
from dashboard.services import config as svc_config  # noqa: E402
from dashboard.services import data_service, prediction_service  # noqa: E402
from dashboard.services import provenance as prov  # noqa: E402
from dashboard.services import units  # noqa: E402

MODEL_FEATURES = tuple(svc_config.MODEL_FEATURES)
FEATURE_STEPS: dict[str, float] = {
    "NDVI": 0.01,
    "NDBI": 0.01,
    "MNDWI": 0.01,
    "Albedo": 0.01,
    "DEM": 10.0,
    "Pop_Density": 10.0,
    "Built_Fraction": 100.0,
}


def _input_key(city: str, feature: str) -> str:
    slug = "".join(character if character.isalnum() else "_" for character in city.lower())
    return f"direct_input_{slug}_{feature}"


def _feature_format(feature: str) -> str:
    decimals = units.get_unit_definition(feature).decimals
    return f"%.{max(int(decimals), 2)}f"


def _reset_city_selection() -> None:
    """Reset search, city selection, prediction model and any stored prediction."""
    default_city = str(st.session_state.get("explorer_default_city", "Riyadh"))
    st.session_state["explorer_city_search"] = ""
    st.session_state.pop("explorer_city", None)
    st.session_state["explorer_city_reset_to"] = default_city
    st.session_state.pop("explorer_prediction_model", None)
    st.session_state.pop("explorer_prediction_result", None)


def _clear_prediction_result() -> None:
    st.session_state.pop("explorer_prediction_result", None)


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:  # pragma: no cover - defensive
            pass
    return str(value)


def _metric_frame(row: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("Observed mean LST (°C)", f"{row['lst_mean']:.2f} °C"),
            ("OOF predicted mean LST (°C)", f"{row['pred_mean']:.2f} °C"),
            ("Bias (pred − obs, °C)", f"{row['bias_c']:+.2f} °C"),
            ("Pixel MAE (°C)", f"{row['mae_c']:.2f} °C"),
            ("Within-city RMSE (°C)", f"{row['rmse_c']:.2f} °C"),
            ("Residual 5th percentile (°C)", f"{row['resid_p05']:+.2f} °C"),
            ("Residual 95th percentile (°C)", f"{row['resid_p95']:+.2f} °C"),
            ("Observed LST SD (°C)", f"{row['lst_std']:.2f} °C"),
            ("Samples (pixels)", f"{int(row['n']):,}"),
            ("In transfer training set", "yes" if row["model_seen_city"] else "no (unseen)"),
            ("Dominant transfer feature", str(row["driver_transfer"])),
            ("Dominant random feature", str(row["driver_random"])),
        ],
        columns=["Metric", "Value"],
    )


def _render_prediction_result(
    result: Mapping[str, Any],
    observed_row: pd.Series,
    city: str,
    display_names: Mapping[str, str],
) -> None:
    if result.get("ui_error"):
        ui.error_state(
            "Direct prediction not run: missing or non-numeric input",
            str(result["ui_error"]),
            [
                "All seven predictors are required: " + ", ".join(MODEL_FEATURES) + ".",
                "Missing values are not silently imputed by the direct prediction form.",
                "Observed LST is never required or accepted as a predictor.",
            ],
        )
        return

    envelope = result.get("envelope")
    if not isinstance(envelope, Mapping) or not envelope.get("ok"):
        error_block = (envelope or {}).get("error") or {}
        details = [
            f"Error type: {error_block.get('type', 'unknown')}",
            f"Operation: {error_block.get('operation', 'predict_single')}",
            f"Exception: {error_block.get('exception', 'unknown')}",
            f"Message: {error_block.get('message', 'The saved pipeline rejected the input.')}",
        ]
        ui.error_state(
            "Direct prediction rejected by the saved pipeline",
            "The submitted values did not pass the existing PredictionEngine validation. "
            "No value was replaced and no prediction was produced.",
            details,
        )
        ui.caption(
            "Invalid inputs are rejected by the saved engine; the dashboard does not clamp, "
            "impute or silently replace them. Correct the value and submit again."
        )
        return

    record = dict(envelope.get("data") or {})
    provenance_payload = dict(envelope.get("provenance") or {})
    warnings = [str(item) for item in (envelope.get("warnings") or [])]
    predicted_value = float(record["lst_pred_c"])
    model_key = str(record.get("model", result.get("model", "")))
    model_display = display_names.get(model_key, model_key)
    source_type = str(provenance_payload.get("source_type", "direct_prediction")).replace(
        "_", " "
    )
    status = str(record.get("status", "ok"))
    pop_flag = int(record.get("pop_density_missing", 0) or 0)
    albedo_flag = int(record.get("albedo_clipped", 0) or 0)

    ui.note(
        f"<strong>Predicted Land Surface Temperature (LST): {predicted_value:.2f} °C</strong>"
        f"<p>Model: {html.escape(model_display)} "
        f"(<code>{html.escape(model_key)}</code>) · Pipeline status: "
        f"{html.escape(status)}.</p>",
        teal=True,
    )

    predicted_col, observed_col = st.columns(2, gap="large")
    with predicted_col:
        ui.metric_card(
            "Predicted Land Surface Temperature (LST)",
            f"{predicted_value:.2f} °C",
            model_display,
            tone="teal",
        )
    with observed_col:
        ui.metric_card(
            "Observed mean LST (city-level reference)",
            f"{observed_row['lst_mean']:.2f} °C",
            city,
            tone="accent",
        )
    if warnings:
        ui.note(
            "<strong>Data-quality warning(s) from the saved pipeline.</strong><br>"
            + "<br>".join(html.escape(warning) for warning in warnings),
            teal=False,
        )
        ui.caption(
            "Cleaning flags raised: "
            f"Pop_Density GHSL sentinel flag = {pop_flag}; Albedo clipping flag = {albedo_flag}. "
            "The engine's documented cleaning rules were applied and surfaced here; no other "
            "value was silently replaced."
        )
    cleaning_summary = []
    if pop_flag:
        cleaning_summary.append(
            "GHSL Pop_Density no-data sentinel (-200) converted to missing and imputed inside the saved pipeline"
        )
    if albedo_flag:
        cleaning_summary.append(
            "Albedo outside [0, 1] clipped by the saved cleaning rules"
        )
    cleaning_text = "; ".join(cleaning_summary) if cleaning_summary else "; ".join(warnings)

    details = pd.DataFrame(
        [
            ("City label", city),
            ("Model key", model_key),
            ("Model display name", model_display),
            ("Pipeline status", status),
            *([("Cleaning status", cleaning_text)] if cleaning_text else []),
            (
                "Cleaning flags",
                f"pop_density_missing = {pop_flag}; albedo_clipped = {albedo_flag}",
            ),
        ],
        columns=["Field", "Value"],
    )
    st.dataframe(details, hide_index=True, use_container_width=True)

    submitted = dict(result.get("values") or {})
    input_rows = []
    for feature in MODEL_FEATURES:
        definition = units.get_unit_definition(feature)
        processed_value = record.get(feature)
        input_rows.append(
            {
                "Predictor": feature,
                "Description": definition.long_name,
                "Authoritative unit": definition.unit,
                "Submitted value": units.format_feature_value(feature, submitted.get(feature)),
                "Engine-processed value": units.format_feature_value(feature, processed_value),
            }
        )
    st.dataframe(pd.DataFrame(input_rows), hide_index=True, use_container_width=True)

    export_payload = {
        "city": city,
        "model": model_key,
        "source_type": source_type,
        "submitted_values": submitted,
        "predicted_lst_c": predicted_value,
        "cleaning_flags": {
            "pop_density_missing": pop_flag,
            "albedo_clipped": albedo_flag,
        },
        "warnings": warnings,
        "provenance": provenance_payload,
        "envelope": envelope,
    }
    file_stem = "".join(
        character if character.isalnum() else "_" for character in city.lower()
    ).strip("_")
    st.download_button(
        "Download prediction JSON",
        data=json.dumps(export_payload, indent=2, ensure_ascii=False, default=_json_default),
        file_name=f"direct_prediction_{file_stem}_{model_key}.json",
        mime="application/json",
        key="explorer_download_prediction",
    )


def main() -> None:
    ui.setup_page("City Explorer")
    problems = data.preflight()
    if problems:
        ui.error_state(
            "Required exports are missing.",
            "Run the listed remediation commands from the project root, then reload.",
            problems,
        )
        st.stop()

    cities = data.load_cities()
    oof = data.load_oof()
    names = cities["City"].tolist()

    requested = st.query_params.get("city", "")
    if isinstance(requested, list):
        requested = requested[0] if requested else ""
    default_city = requested if requested in names else "Riyadh"
    st.session_state["explorer_default_city"] = default_city

    ui.page_header("City Explorer")

    controls = st.columns([1.15, 1.85], gap="large")
    with controls[0]:
        search_text = st.text_input(
            "Search cities",
            key="explorer_city_search",
            placeholder="Type part of a city name…",
            help=(
                "Filters the city list. Clear the text or use Reset selection to show "
                f"all {len(names)} cities again."
            ),
        )
        query = str(search_text or "").strip().lower()
        matches = [name for name in names if query in name.lower()] if query else names
        if not matches:
            st.caption(
                f"No city matches “{str(search_text).strip()}”; showing all {len(names)} cities."
            )
        elif query:
            st.caption(f"{len(matches)} of {len(names)} cities match “{str(search_text).strip()}”.")
        options = matches or names
        pending_city = st.session_state.pop("explorer_city_reset_to", None)
        current_city = (
            pending_city
            if pending_city is not None
            else st.session_state.get("explorer_city", default_city)
        )
        if current_city not in options:
            current_city = default_city if default_city in options else options[0]
        city_index = options.index(current_city)
        st.button(
            "Reset selection",
            key="explorer_city_reset",
            on_click=_reset_city_selection,
            help="Clear the city search, return to the default city and clear any direct prediction result.",
        )
        city = st.selectbox(
            "City",
            options,
            index=city_index,
            key="explorer_city",
        )
    with controls[1]:
        model_choice = st.radio(
            "SHAP model",
            ["Transfer model (24 training cities)", "Random-split model"],
            horizontal=True,
            key="explorer_model",
        )
    model_key = "transfer" if model_choice.startswith("Transfer") else "random"

    stored_result = st.session_state.get("explorer_prediction_result")
    if stored_result and stored_result.get("city") != city:
        st.session_state.pop("explorer_prediction_result", None)
        stored_result = None

    row = cities.loc[cities["City"] == city].iloc[0]
    city_oof = oof.loc[oof["City"] == city].copy()
    city_shap = data.city_shap(city, model_key)

    seen_label = "Seen city" if row["model_seen_city"] else "Unseen city"
    ui.kpis(
        [
            {
                "label": "Observed mean LST",
                "value": f"{row['lst_mean']:.1f} °C",
                "note": f"{seen_label} · {int(row['n']):,} pixels",
                "tone": "accent",
            },
            {
                "label": "OOF prediction",
                "value": f"{row['pred_mean']:.1f} °C",
                "note": "GroupKFold out-of-fold XGBoost",
            },
            {
                "label": "Bias",
                "value": f"{row['bias_c']:+.1f} °C",
                "note": "Positive = over-prediction",
                "tone": "warn" if abs(row["bias_c"]) > 8 else "",
            },
            {
                "label": "Within-city RMSE",
                "value": f"{row['rmse_c']:.1f} °C",
                "note": "Pixel-level OOF, this city only",
                "tone": "teal",
            },
            {
                "label": "Dominant driver",
                "value": str(row["driver_transfer"]),
                "note": f"{row['driver_transfer_share']:.0%} of mean |SHAP|",
            },
            {
                "label": "Driver agreement",
                "value": "Yes" if row["driver_agreement"] else "No",
                "note": f"Random model: {row['driver_random']}",
            },
        ]
    )

    if city in cfg.CITY_NOTES:
        ui.note(cfg.CITY_NOTES[city])

    ui.section('Within-city error')
    left, right = st.columns([1.25, 1.0], gap="large")
    with left:
        st.altair_chart(
            charts.residual_histogram(city_oof, bias=float(row["bias_c"])),
            use_container_width=True,
        )
    with right:
        st.dataframe(
            _metric_frame(row),
            hide_index=True,
            use_container_width=True,
            height=430,
        )


    ui.section('What shapes the prediction?')
    left, right = st.columns([1.15, 1.0], gap="large")
    with left:
        st.altair_chart(charts.shap_signed_bars(city_shap), use_container_width=True)
    with right:
        st.altair_chart(charts.feature_profile(row, cities), use_container_width=True)

    with st.expander("Full attribute row"):
        frame = cities.loc[cities["City"] == city].iloc[[0]].T
        frame.columns = ["Value"]
        frame["Value"] = frame["Value"].astype(str)
        st.dataframe(frame, use_container_width=True)


    # ------------------------------------------------------------------
    # Phase 10.5C: searchable city selector + direct saved-pipeline workflow
    # ------------------------------------------------------------------
    ui.section('Predict Land Surface Temperature')
    ui.metric_card(
        "Observed mean LST (city-level reference)",
        f"{row['lst_mean']:.2f} °C",
        f"{city} · {int(row['n']):,} pixels",
        tone="accent",
    )

    try:
        catalog = prediction_service.model_catalog()
        model_options = list(catalog["available_models"])
        recommended_key = str(catalog["recommended_model"])
        display_names = dict(catalog["model_display_names"])
        catalog_error = ""
    except Exception as exc:  # noqa: BLE001 - displayed as an explicit error state
        catalog = None
        model_options = []
        recommended_key = ""
        display_names = {}
        catalog_error = str(exc)

    if catalog is None or not model_options:
        ui.error_state(
            "Direct prediction is unavailable because saved models could not be loaded.",
            "The saved model catalog or metadata could not be read. No fallback model is guessed.",
            [catalog_error or "No saved model files were found."],
        )
        return

    default_model = recommended_key if recommended_key in model_options else model_options[0]
    city_values = data_service.city_feature_values(city)

    ui.section('Predict from seven city-level predictors')

    with st.form("direct_prediction_form", border=True, clear_on_submit=False):
        columns = st.columns(3, gap="medium")
        for index, feature in enumerate(MODEL_FEATURES):
            definition = units.get_unit_definition(feature)
            with columns[index % 3]:
                st.number_input(
                    f"{feature} — {definition.unit}",
                    value=float(city_values[feature]),
                    step=float(FEATURE_STEPS[feature]),
                    format=_feature_format(feature),
                    key=_input_key(city, feature),
                    help=definition.description,
                )
        model_key_selected = st.selectbox(
            "Saved model for direct prediction",
            model_options,
            index=model_options.index(default_model),
            format_func=lambda key: display_names.get(key, key),
            key="explorer_prediction_model",
            help=(
                f"Default is the selected unseen-city pipeline from model metadata "
                f"({default_model}). Every option is a saved read-only joblib pipeline."
            ),
        )
        submitted_form = st.form_submit_button(
            "Predict Land Surface Temperature (LST)",
            type="primary",
            use_container_width=True,
        )

    if submitted_form:
        submitted_values: dict[str, float] = {}
        missing_inputs: list[str] = []
        for feature in MODEL_FEATURES:
            raw_value = st.session_state.get(_input_key(city, feature))
            try:
                numeric_value = float(raw_value) if raw_value is not None else float("nan")
            except (TypeError, ValueError):
                numeric_value = float("nan")
            if not math.isfinite(numeric_value):
                missing_inputs.append(feature)
            else:
                submitted_values[feature] = numeric_value
        if missing_inputs:
            st.session_state["explorer_prediction_result"] = {
                "city": city,
                "model": str(model_key_selected),
                "values": dict(submitted_values),
                "envelope": None,
                "ui_error": (
                    "Missing or non-numeric predictor value(s): "
                    + ", ".join(missing_inputs)
                    + ". All seven predictors are required."
                ),
            }
        else:
            envelope = prediction_service.predict_single(
                city,
                submitted_values,
                model=str(model_key_selected),
            )
            st.session_state["explorer_prediction_result"] = {
                "city": city,
                "model": str(model_key_selected),
                "values": dict(submitted_values),
                "envelope": envelope,
                "ui_error": None,
            }
        stored_result = st.session_state["explorer_prediction_result"]

    result_for_city = (
        stored_result if stored_result and stored_result.get("city") == city else None
    )
    if result_for_city is not None:
        _render_prediction_result(result_for_city, row, city, display_names)
        st.button(
            "Clear prediction result",
            key="explorer_clear_prediction",
            on_click=_clear_prediction_result,
        )



main()
