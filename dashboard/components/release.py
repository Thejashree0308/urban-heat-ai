"""Read-only presentation of published maps and session snapshots."""
import json
import pandas as pd
import streamlit as st

from dashboard.services import provenance as prov, units


def gallery(root, *, compact=False, selected=None):
    st.subheader("QGIS layout downloads")
    folder = root / "outputs" / "maps"
    layouts = sorted(folder.glob("Urban_Heat_*.png"))
    if not layouts:
        st.info("No published layouts are available.")
        return
    if selected is None:
        selected = st.selectbox("Published layout", [p.stem for p in layouts],
                            format_func=lambda name: name[11:].replace("_", " "))
    if not compact:
        st.caption("Static city-level maps from outputs/maps. Prediction layouts use archived evaluation results. Session inputs do not alter these files.")
    for suffix in ("png", "pdf"):
        path = folder / f"{selected}.{suffix}"
        try:
            content = path.read_bytes()
        except OSError:
            st.warning(f"Unavailable layout file {path.name}")
            continue
        if suffix == "png":
            if compact:
                # A4 landscape layout in 04_build_layouts.py. Keep the legend
                # above 73 mm and scale bar above 159 mm. Downloads stay intact.
                st.markdown("""<style>
                .st-key-gis_preview img {
                    clip-path: polygon(0 0,100% 0,100% 35%,70% 35%,70% 75.8%,0 75.8%);
                    margin-bottom: -16%;
                }
                </style>""", unsafe_allow_html=True)
                with st.container(key="gis_preview"):
                    st.image(content, use_container_width=True)
            else:
                st.image(content, use_container_width=True)
        st.download_button(f"Download {suffix.upper()}", content, path.name,
                           "image/png" if suffix == "png" else "application/pdf")


def direct_table(snapshot):
    rows = []
    for item in snapshot.get("cities", []):
        obs, pred = item.get("observed_lst_c"), item.get("predicted_lst_c")
        rows.append({"City": item["city"], "Pipeline": snapshot["model"],
                     "Observed (°C)": obs, "Direct (°C)": pred,
                     "Direct minus observed (°C)": None if None in (obs, pred) else pred - obs})
    return pd.DataFrame(rows)


def session_files(result):
    payload = {**result, "units": units.unit_table(), "ollama_enabled": False,
               "source": "Direct saved pipeline, session inputs",
               "caveats": [prov.DIRECT_VS_OOF_CAVEAT, prov.COHORT_CAVEAT,
                           prov.SHAP_NON_CAUSAL_CAVEAT, prov.LST_CAVEAT, prov.GHSL_UNIT_CAVEAT]}
    # Convert numpy scalars and missing numeric inputs to strict JSON.
    clean = json.loads(pd.Series(payload, dtype=object).to_json(double_precision=15))
    encode = lambda value: json.dumps(value, ensure_ascii=False, allow_nan=False)
    row = {key: encode(val) if isinstance(val, (dict, list)) else val for key, val in clean.items()}
    return {"json": encode(clean).encode(), "csv": pd.DataFrame([row]).to_csv(index=False).encode()}


def downloads():
    st.caption("Latest successful snapshots retained in this session. Check the city and pipeline before downloading. Nested CSV fields contain JSON.")
    for title, key in (("City Explorer", "explorer_prediction_result"),
                       ("AI Explainability", "ai_explanation_result")):
        result = st.session_state.get(key) or {}
        if not (result.get("envelope") or {}).get("ok"):
            st.info(f"Run {title} to enable its downloads.")
            continue
        st.write(f"{title} · {result['city']} · {result['model']}")
        for ext, content in session_files(result).items():
            st.download_button(f"{title} {ext.upper()}", content, f"{key}.{ext}",
                               "application/json" if ext == "json" else "text/csv")
    snapshot = st.session_state.get("cmp_result")
    if snapshot and st.session_state.get("cmp_exports"):
        st.write(f"City Comparison · {snapshot['model']} · {snapshot['generated_at_utc']}")
        st.dataframe(direct_table(snapshot), hide_index=True)
        for item in st.session_state["cmp_exports"].values():
            st.download_button(item["label"], item["data"], item["filename"], item["mime"])
    else:
        st.info("Generate a City Comparison to enable the five comparison exports.")
