"""Altair chart builders for the dashboard.

Every chart is a pure function of a dataframe, so pages stay declarative and
the same chart can be reused in different views.
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from . import config as cfg

FONT = "Segoe UI, Inter, system-ui, sans-serif"
INK = "#1c1917"
MUTED = "#57534e"
GRID = "#eeeae4"
DRIVER_DOMAIN = ["NDBI", "MNDWI", "DEM", "Albedo", "NDVI", "Built_Fraction", "Pop_Density"]
DRIVER_RANGE = [cfg.DRIVER_COLORS[name] for name in DRIVER_DOMAIN]
MODEL_DOMAIN = ["dummy", "linear", "random_forest", "xgboost"]
MODEL_RANGE = ["#a8a29e", "#0f766e", "#2563eb", "#c2410c"]


def _style(chart: alt.Chart, height: int = 320) -> alt.Chart:
    return (
        chart.properties(height=height)
        .configure_view(stroke=None)
        .configure_axis(
            labelFont=FONT,
            titleFont=FONT,
            labelColor=MUTED,
            titleColor="#44403c",
            gridColor=GRID,
            domainColor="#d6d3d1",
            tickColor="#d6d3d1",
            labelFontSize=11,
            titleFontSize=11,
            titlePadding=8,
        )
        .configure_legend(
            labelFont=FONT,
            titleFont=FONT,
            labelColor=MUTED,
            titleColor="#44403c",
            labelFontSize=11,
            titleFontSize=11,
        )
        .configure_title(font=FONT, color=INK, fontSize=13, anchor="start")
    )


# ---------------------------------------------------------------------------
# City ranking
# ---------------------------------------------------------------------------
def anomaly_bars(cities: pd.DataFrame, height: int = 460) -> alt.Chart:
    frame = cities.copy()
    frame["direction"] = np.where(frame["lst_anomaly"] >= 0, "Above global mean", "Below global mean")
    frame["label"] = frame["lst_mean"].round(1)
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("lst_anomaly:Q", title="City mean LST minus the 30-city mean (°C)"),
            y=alt.Y("City:N", sort="-x", title=None),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(
                    domain=["Above global mean", "Below global mean"],
                    range=["#c2410c", "#0f766e"],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("City:N"),
                alt.Tooltip("lst_mean:Q", title="Mean LST (°C)", format=".1f"),
                alt.Tooltip("lst_anomaly:Q", title="Anomaly (°C)", format="+.1f"),
                alt.Tooltip("driver_transfer:N", title="Dominant driver"),
            ],
        )
        .properties(title="City mean LST relative to the 30-city mean")
    )
    return _style(chart, height)


def driver_counts(cities: pd.DataFrame, height: int = 260) -> alt.Chart:
    counts = (
        cities["driver_transfer"]
        .value_counts()
        .rename_axis("feature")
        .reset_index(name="cities")
    )
    domain = counts["feature"].tolist()
    chart = (
        alt.Chart(counts)
        .mark_arc(innerRadius=62, outerRadius=100, stroke="#ffffff", strokeWidth=2)
        .encode(
            theta=alt.Theta("cities:Q"),
            color=alt.Color(
                "feature:N",
                scale=alt.Scale(
                    domain=domain,
                    range=[cfg.DRIVER_COLORS[name] for name in domain],
                ),
                legend=alt.Legend(title="Dominant feature"),
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("cities:Q", title="Cities"),
            ],
        )
        .properties(title="Dominant transfer-model feature")
    )
    return _style(chart, height)


# ---------------------------------------------------------------------------
# Model performance
# ---------------------------------------------------------------------------
def model_metric_bars(
    metrics: pd.DataFrame, metric: str, title: str, height: int = 300
) -> alt.Chart:
    frame = metrics.copy()
    frame["model_label"] = frame["model"].map(cfg.MODEL_LABELS).fillna(frame["model"])
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadius=4)
        .encode(
            x=alt.X("model_label:N", title=None, sort=None),
            y=alt.Y(f"{metric}:Q", title=title),
            color=alt.Color(
                "model:N",
                scale=alt.Scale(domain=MODEL_DOMAIN, range=MODEL_RANGE),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("model_label:N", title="Model"),
                alt.Tooltip(f"{metric}:Q", title=metric.upper(), format=".2f"),
            ],
        )
        .properties(title=title)
    )
    return _style(chart, height)


def design_rmse_bars(
    random_metrics: pd.DataFrame,
    group_summary: pd.DataFrame,
    height: int = 320,
) -> alt.Chart:
    """Grouped bars contrasting random-split and GroupKFold RMSE by model."""
    random_models = set(random_metrics["model"].astype(str))
    group_models = set(group_summary["model"].astype(str))
    common = [model for model in MODEL_DOMAIN if model in random_models & group_models]
    records = []
    for model in common:
        random_row = random_metrics.loc[random_metrics["model"] == model].iloc[0]
        group_row = group_summary.loc[group_summary["model"] == model].iloc[0]
        records.append(
            {
                "model": model,
                "model_label": cfg.MODEL_LABELS.get(model, model),
                "Random 80/20 holdout": float(random_row["rmse"]),
                "GroupKFold unseen cities": float(group_row["rmse_mean"]),
                "group_sd": float(group_row["rmse_std"]),
            }
        )
    frame = pd.DataFrame(records)
    long = frame.melt(
        id_vars=["model", "model_label", "group_sd"],
        value_vars=["Random 80/20 holdout", "GroupKFold unseen cities"],
        var_name="design",
        value_name="rmse",
    )
    order = [cfg.MODEL_LABELS[model] for model in common]
    chart = (
        alt.Chart(long)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("model_label:N", title=None, sort=order),
            y=alt.Y("rmse:Q", title="RMSE (°C)"),
            xOffset=alt.XOffset(
                "design:N", sort=["Random 80/20 holdout", "GroupKFold unseen cities"]
            ),
            color=alt.Color(
                "design:N",
                scale=alt.Scale(
                    domain=["Random 80/20 holdout", "GroupKFold unseen cities"],
                    range=["#0f766e", "#c2410c"],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("model_label:N", title="Model"),
                alt.Tooltip("design:N", title="Design"),
                alt.Tooltip("rmse:Q", title="RMSE (°C)", format=".2f"),
                alt.Tooltip("group_sd:Q", title="GroupKFold fold SD (°C)", format=".2f"),
            ],
        )
        .properties(title="Random 80/20 holdout vs unseen-city GroupKFold RMSE")
    )
    return _style(chart, height)


def coverage_bars(metrics: pd.DataFrame, height: int = 300) -> alt.Chart:
    frame = metrics.copy()
    frame["model_label"] = frame["model"].map(cfg.MODEL_LABELS).fillna(frame["model"])
    long = frame.melt(
        id_vars=["model", "model_label"],
        value_vars=["within_2c", "within_5c"],
        var_name="window",
        value_name="share",
    )
    long["window"] = long["window"].map({"within_2c": "Within ±2 °C", "within_5c": "Within ±5 °C"})
    chart = (
        alt.Chart(long)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("model_label:N", title=None, sort=None),
            y=alt.Y("share:Q", title="Share of held-out rows", axis=alt.Axis(format="%")),
            xOffset=alt.XOffset("window:N", sort=["Within ±2 °C", "Within ±5 °C"]),
            color=alt.Color(
                "window:N",
                scale=alt.Scale(
                    domain=["Within ±2 °C", "Within ±5 °C"],
                    range=["#f59e0b", "#0f766e"],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("model_label:N", title="Model"),
                alt.Tooltip("window:N", title="Window"),
                alt.Tooltip("share:Q", title="Share", format=".1%"),
            ],
        )
        .properties(title="Error-window coverage")
    )
    return _style(chart, height)


def fold_dotplot(folds: pd.DataFrame, height: int = 330) -> alt.Chart:
    frame = folds.copy()
    frame["model_label"] = frame["model"].map(cfg.MODEL_LABELS).fillna(frame["model"])
    order = [cfg.MODEL_LABELS[name] for name in ["xgboost", "random_forest", "linear", "dummy"]]
    points = (
        alt.Chart(frame)
        .mark_circle(size=90, opacity=0.75, stroke="#ffffff", strokeWidth=1)
        .encode(
            x=alt.X("rmse:Q", title="Fold RMSE (°C)"),
            y=alt.Y("model_label:N", sort=order, title=None),
            color=alt.Color(
                "model_label:N",
                scale=alt.Scale(
                    domain=order,
                    range=["#c2410c", "#2563eb", "#0f766e", "#a8a29e"],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("model_label:N", title="Model"),
                alt.Tooltip("fold:O", title="Fold"),
                alt.Tooltip("rmse:Q", title="RMSE (°C)", format=".2f"),
                alt.Tooltip("test_cities:N", title="Held-out cities"),
            ],
        )
    )
    means = (
        alt.Chart(frame.groupby("model_label", as_index=False)["rmse"].mean())
        .mark_tick(size=22, thickness=3, color=INK)
        .encode(x="rmse:Q", y=alt.Y("model_label:N", sort=order))
    )
    return _style((points + means).properties(title="Fold-to-fold spread dominates the model ranking"), height)


def calibration_scatter(cities: pd.DataFrame, stats: dict, height: int = 430) -> alt.Chart:
    frame = cities.copy()
    low = min(frame["lst_mean"].min(), frame["pred_mean"].min()) - 1.5
    high = max(frame["lst_mean"].max(), frame["pred_mean"].max()) + 1.5
    diagonal = pd.DataFrame({"observed": [low, high], "predicted": [low, high]})
    points = (
        alt.Chart(frame)
        .mark_circle(size=95, opacity=0.9, stroke="#1c1917", strokeWidth=0.5)
        .encode(
            x=alt.X("lst_mean:Q", title="Observed city mean LST (°C)", scale=alt.Scale(domain=[low, high])),
            y=alt.Y("pred_mean:Q", title="OOF predicted city mean LST (°C)", scale=alt.Scale(domain=[low, high])),
            color=alt.Color(
                "rmse_c:Q",
                scale=alt.Scale(scheme="viridis"),
                legend=alt.Legend(title="Within-city RMSE (°C)"),
            ),
            tooltip=[
                alt.Tooltip("City:N"),
                alt.Tooltip("lst_mean:Q", title="Observed (°C)", format=".1f"),
                alt.Tooltip("pred_mean:Q", title="Predicted (°C)", format=".1f"),
                alt.Tooltip("bias_c:Q", title="Bias (°C)", format="+.1f"),
                alt.Tooltip("rmse_c:Q", title="RMSE (°C)", format=".1f"),
            ],
        )
    )
    line = (
        alt.Chart(diagonal)
        .mark_line(strokeDash=[6, 4], color="#78716c", strokeWidth=1.4)
        .encode(x="observed:Q", y="predicted:Q")
    )
    chart = (
        (points + line)
        .properties(
            title=(
                f"City means: Pearson r = {stats['pearson_r']:.2f}, "
                f"MAE = {stats['city_mean_mae']:.2f} °C · dashed line is 1:1"
            )
        )
    )
    return _style(chart, height)


def bias_bars(cities: pd.DataFrame, top: int = 12, height: int = 340) -> alt.Chart:
    frame = (
        cities.reindex(cities["bias_c"].abs().sort_values(ascending=False).index)
        .head(top)
        .copy()
    )
    frame["label"] = frame["bias_c"].round(1)
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("bias_c:Q", title="Bias = predicted − observed (°C)"),
            y=alt.Y("City:N", sort="-x", title=None),
            color=alt.Color(
                "bias_c:Q",
                scale=alt.Scale(scheme="redblue", domain=[-30, 30]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("City:N"),
                alt.Tooltip("bias_c:Q", title="Bias (°C)", format="+.1f"),
                alt.Tooltip("rmse_c:Q", title="Within-city RMSE (°C)", format=".1f"),
            ],
        )
        .properties(title=f"Largest absolute biases (top {top})")
    )
    return _style(chart, height)


# ---------------------------------------------------------------------------
# City explorer
# ---------------------------------------------------------------------------
def residual_histogram(oof_city: pd.DataFrame, bias: float, height: int = 300) -> alt.Chart:
    frame = oof_city.copy()
    frame["residual"] = frame["pred_xgboost"] - frame["y_true"]
    base = (
        alt.Chart(frame)
        .mark_bar(color="#c2410c", opacity=0.8, cornerRadius=2)
        .encode(
            x=alt.X("residual:Q", bin=alt.Bin(maxbins=32), title="Residual = prediction − observed (°C)"),
            y=alt.Y("count():Q", title="Pixels"),
            tooltip=[alt.Tooltip("count():Q", title="Pixels")],
        )
        .properties(title="Out-of-fold residuals for this city")
    )
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="#1c1917", strokeWidth=1.2).encode(x="x:Q")
    mean = (
        alt.Chart(pd.DataFrame({"x": [bias]}))
        .mark_rule(color="#f59e0b", strokeWidth=2, strokeDash=[5, 3])
        .encode(x="x:Q")
    )
    return _style(base + zero + mean, height)


def shap_signed_bars(city_shap: pd.DataFrame, height: int = 300) -> alt.Chart:
    frame = city_shap.copy()
    frame["direction"] = np.where(frame["mean_shap"] >= 0, "Increases prediction", "Decreases prediction")
    frame["feature_label"] = frame["feature"].map(lambda f: cfg.FEATURE_INFO[f]["name"])
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("mean_shap:Q", title="Mean SHAP value (°C)"),
            y=alt.Y("feature_label:N", sort="-x", title=None),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(
                    domain=["Increases prediction", "Decreases prediction"],
                    range=["#b91c1c", "#0f766e"],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("feature_label:N", title="Feature"),
                alt.Tooltip("mean_shap:Q", title="Mean SHAP (°C)", format="+.2f"),
                alt.Tooltip("mean_abs_shap:Q", title="Mean |SHAP| (°C)", format=".2f"),
            ],
        )
        .properties(title="Per-city SHAP attribution")
    )
    return _style(chart, height)


def dynamic_shap_bars(
    feature_contributions: pd.DataFrame | list[dict],
    *,
    title: str = "Dynamic SHAP contributions for this city-level input",
    height: int = 340,
) -> alt.Chart:
    """Horizontal diverging SHAP bars for one dynamic city-level explanation.

    Positive contributions extend right and negative contributions extend left
    from a zero reference rule; rows are ordered by absolute SHAP contribution.
    Colours are neutral (amber/blue) and the legend states the model-behaviour
    meaning only: above or below the model's expected baseline value.  The
    chart never implies that a positive contribution is harmful or that a
    negative contribution is beneficial.
    """
    frame = pd.DataFrame(feature_contributions).copy()
    if frame.empty:
        raise ValueError("dynamic_shap_bars requires at least one feature contribution.")
    for column in ("feature", "shap_value_c"):
        if column not in frame.columns:
            raise ValueError(f"dynamic_shap_bars is missing required column {column!r}.")
    frame["feature"] = frame["feature"].astype(str)
    frame["shap_value_c"] = pd.to_numeric(frame["shap_value_c"], errors="raise").astype(float)
    if "abs_shap_c" not in frame.columns:
        frame["abs_shap_c"] = frame["shap_value_c"].abs()
    frame["abs_shap_c"] = pd.to_numeric(frame["abs_shap_c"], errors="raise").astype(float)
    numeric = frame[["shap_value_c", "abs_shap_c"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("dynamic_shap_bars received a non-finite SHAP contribution.")

    order = (
        frame.sort_values(["abs_shap_c", "feature"], ascending=[False, True], kind="mergesort")[
            "feature"
        ]
        .drop_duplicates()
        .tolist()
    )
    positive_label = "Positive (+°C): above model expected baseline"
    negative_label = "Negative (−°C): below model expected baseline"
    frame["direction_label"] = np.where(
        frame["shap_value_c"] >= 0, positive_label, negative_label
    )
    frame["shap_label"] = frame["shap_value_c"].map(lambda value: f"{float(value):+.3f} °C")

    tooltip = [
        alt.Tooltip("feature:N", title="Feature"),
        alt.Tooltip("shap_value_c:Q", title="SHAP contribution (°C)", format="+.3f"),
        alt.Tooltip("direction_label:N", title="Interpretation"),
    ]
    if "value_status" in frame.columns:
        tooltip.append(alt.Tooltip("value_status:N", title="Value status"))
    if "rank" in frame.columns:
        tooltip.append(alt.Tooltip("rank:Q", title="Absolute-SHAP rank", format="d"))

    x_encoding = alt.X(
        "shap_value_c:Q",
        title="SHAP contribution to predicted LST (°C)",
        scale=alt.Scale(zero=True),
        axis=alt.Axis(format="+.1f"),
    )
    y_encoding = alt.Y("feature:N", sort=order, title=None)
    bars = (
        alt.Chart(frame)
        .mark_bar(cornerRadius=3, size=22)
        .encode(
            x=x_encoding,
            y=y_encoding,
            color=alt.Color(
                "direction_label:N",
                scale=alt.Scale(
                    domain=[positive_label, negative_label],
                    range=["#b45309", "#2563eb"],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=tooltip,
        )
    )
    text_style = dict(font=FONT, fontSize=10, color=INK, baseline="middle")
    text_x = alt.X("shap_value_c:Q", scale=alt.Scale(zero=True))
    positive_text = (
        alt.Chart(frame.loc[frame["shap_value_c"] >= 0])
        .mark_text(align="left", dx=4, **text_style)
        .encode(x=text_x, y=y_encoding, text="shap_label:N")
    )
    negative_text = (
        alt.Chart(frame.loc[frame["shap_value_c"] < 0])
        .mark_text(align="right", dx=-4, **text_style)
        .encode(x=text_x, y=y_encoding, text="shap_label:N")
    )
    zero = (
        alt.Chart(pd.DataFrame({"zero": [0.0]}))
        .mark_rule(color=INK, strokeWidth=1.2)
        .encode(x="zero:Q")
    )
    chart = (bars + zero + positive_text + negative_text).properties(title=title)
    return _style(chart, height)


def feature_profile(city_row: pd.Series, cities: pd.DataFrame, height: int = 300) -> alt.Chart:
    records = []
    for feature in cfg.FEATURES:
        column = f"{feature.lower()}_mean"
        if column not in cities.columns:
            continue
        values = cities[column].astype(float)
        spread = values.std(ddof=0)
        z = float((city_row[column] - values.mean()) / spread) if spread > 0 else 0.0
        records.append(
            {
                "feature": cfg.FEATURE_INFO[feature]["name"],
                "z": z,
                "city_value": float(city_row[column]),
                "city_mean_of_means": float(values.mean()),
            }
        )
    frame = pd.DataFrame(records)
    base = (
        alt.Chart(frame)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("z:Q", title="City mean versus the 30-city spread (SD)"),
            y=alt.Y("feature:N", sort="-x", title=None),
            color=alt.condition(
                alt.datum.z >= 0,
                alt.value("#c2410c"),
                alt.value("#0f766e"),
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("z:Q", title="Standard deviations", format="+.2f"),
                alt.Tooltip("city_value:Q", title="City mean", format=".3f"),
            ],
        )
        .properties(title="Feature profile relative to the other cities")
    )
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="#1c1917", strokeWidth=1).encode(x="x:Q")
    return _style(base + zero, height)


# ---------------------------------------------------------------------------
# SHAP views
# ---------------------------------------------------------------------------
def shap_share_heatmap(long: pd.DataFrame, height: int = 520) -> alt.Chart:
    frame = long.loc[long["model"] == "transfer"].copy()
    totals = frame.groupby("City")["mean_abs_shap"].transform("sum")
    frame["share"] = frame["mean_abs_shap"] / totals
    frame["feature_label"] = frame["feature"].map(lambda f: cfg.FEATURE_INFO[f]["name"])
    dominant = frame.loc[frame.groupby("City")["share"].idxmax()].set_index("City")["feature"]
    feature_rank = {feature: index for index, feature in enumerate(cfg.FEATURES)}
    max_share = frame.groupby("City")["share"].max()
    order = sorted(
        frame["City"].unique(),
        key=lambda city: (feature_rank[dominant[city]], -float(max_share[city])),
    )
    chart = (
        alt.Chart(frame)
        .mark_rect(stroke="#ffffff", strokeWidth=1.5)
        .encode(
            x=alt.X("feature_label:N", title=None, sort=[cfg.FEATURE_INFO[f]["name"] for f in cfg.FEATURES]),
            y=alt.Y("City:N", title=None, sort=order),
            color=alt.Color(
                "share:Q",
                scale=alt.Scale(scheme="magma"),
                legend=alt.Legend(title="Share of mean |SHAP|", format=".0%"),
            ),
            tooltip=[
                alt.Tooltip("City:N"),
                alt.Tooltip("feature_label:N", title="Feature"),
                alt.Tooltip("mean_abs_shap:Q", title="Mean |SHAP| (°C)", format=".2f"),
                alt.Tooltip("share:Q", title="Share", format=".1%"),
            ],
        )
        .properties(title="Row-normalised SHAP mix by city, grouped by dominant feature")
    )
    return _style(chart, height)


def importance_bars(importance: pd.DataFrame, height: int = 320) -> alt.Chart:
    frame = importance.copy().sort_values("mean_abs_shap", ascending=False)
    frame["feature_label"] = frame["feature"].map(lambda f: cfg.FEATURE_INFO[f]["name"])
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadius=3, color="#c2410c")
        .encode(
            x=alt.X("mean_abs_shap:Q", title="Mean |SHAP| (°C)"),
            y=alt.Y("feature_label:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("feature_label:N", title="Feature"),
                alt.Tooltip("mean_abs_shap:Q", title="Mean |SHAP| (°C)", format=".2f"),
                alt.Tooltip("mean_shap:Q", title="Mean SHAP (°C)", format="+.2f"),
            ],
        )
        .properties(title="Global feature importance")
    )
    return _style(chart, height)


def model_shap_comparison(comparison: pd.DataFrame, height: int = 340) -> alt.Chart:
    frame = comparison.copy()
    frame["feature_label"] = frame["feature"].map(lambda f: cfg.FEATURE_INFO[f]["name"])
    model_names = {"xgboost": "XGBoost", "random_forest": "Random forest", "linear": "Linear"}
    frame["model_label"] = frame["model"].map(model_names).fillna(frame["model"])
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("feature_label:N", title=None, sort=None),
            y=alt.Y("mean_abs_shap:Q", title="Mean |SHAP| (°C)"),
            xOffset=alt.XOffset("model_label:N", sort=["XGBoost", "Random forest", "Linear"]),
            color=alt.Color(
                "model_label:N",
                scale=alt.Scale(
                    domain=["XGBoost", "Random forest", "Linear"],
                    range=["#c2410c", "#2563eb", "#0f766e"],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("feature_label:N", title="Feature"),
                alt.Tooltip("model_label:N", title="Model"),
                alt.Tooltip("mean_abs_shap:Q", title="Mean |SHAP| (°C)", format=".2f"),
            ],
        )
        .properties(title="Do the models agree on what matters?")
    )
    return _style(chart, height)


def agreement_bars(cities: pd.DataFrame, height: int = 300) -> alt.Chart:
    frame = (
        cities["driver_agreement"]
        .map({True: "Same dominant feature", False: "Different feature"})
        .value_counts()
        .rename_axis("outcome")
        .reset_index(name="cities")
    )
    chart = (
        alt.Chart(frame)
        .mark_arc(innerRadius=58, outerRadius=95, stroke="#ffffff", strokeWidth=2)
        .encode(
            theta=alt.Theta("cities:Q"),
            color=alt.Color(
                "outcome:N",
                scale=alt.Scale(
                    domain=["Same dominant feature", "Different feature"],
                    range=["#0f766e", "#f59e0b"],
                ),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("outcome:N", title="Outcome"),
                alt.Tooltip("cities:Q", title="Cities"),
            ],
        )
        .properties(title="Random vs transfer driver agreement")
    )
    return _style(chart, height)


# ---------------------------------------------------------------------------
# Geospatial
# ---------------------------------------------------------------------------
def moran_table(metadata: dict) -> pd.DataFrame:
    moran = metadata["moran"]
    return pd.DataFrame(
        [
            {
                "sample": "All 30 cities",
                "n": moran["n"],
                "moran_i": moran["moran_i"],
                "p_sim": moran["p_sim"],
                "median_nearest_km": moran["median_nearest_km"],
            },
            {
                "sample": "Without London",
                "n": moran["without_london"]["n"],
                "moran_i": moran["without_london"]["moran_i"],
                "p_sim": moran["without_london"]["p_sim"],
                "median_nearest_km": moran["without_london"]["median_nearest_km"],
            },
        ]
    )


def driver_legend_frame() -> pd.DataFrame:
    return pd.DataFrame({"feature": DRIVER_DOMAIN, "color": DRIVER_RANGE})


# ---------------------------------------------------------------------------
# City comparison (Phase 10.5E)
# ---------------------------------------------------------------------------
CITY_COMPARISON_PALETTE = [
    "#0f766e",
    "#c2410c",
    "#2563eb",
    "#b45309",
    "#7c3aed",
    "#be185d",
]
OBSERVED_SERIES = "Observed city mean LST"
PREDICTED_SERIES = "Predicted LST (direct saved pipeline)"


def _finite_records(frame: pd.DataFrame, column: str) -> pd.Series:
    numeric = pd.to_numeric(frame[column], errors="coerce")
    values = numeric.astype(float)
    return values.where(np.isfinite(values))


def comparison_observed_predicted(
    frame: pd.DataFrame,
    *,
    show_observed: bool = True,
    show_predicted: bool = True,
    title: str = "Observed vs predicted city-level LST (°C)",
    height: int = 360,
) -> alt.Chart:
    """Grouped bars comparing observed city-mean LST and direct predictions.

    Missing or non-finite values are omitted (never plotted as zero).  Only
    the requested series are included; the axis is shared because both series
    are in °C.  This chart never computes accuracy metrics.
    """
    data = pd.DataFrame(frame).copy()
    if "City" not in data.columns:
        raise ValueError("comparison_observed_predicted requires a City column.")
    city_order = data["City"].astype(str).drop_duplicates().tolist()
    records: list[dict[str, object]] = []
    series_order: list[str] = []
    if show_observed and "observed_lst_c" in data.columns:
        observed = _finite_records(data, "observed_lst_c")
        for city, value in zip(data["City"].astype(str), observed):
            if pd.notna(value):
                records.append({"City": city, "series": OBSERVED_SERIES, "value_c": float(value)})
        if observed.notna().any():
            series_order.append(OBSERVED_SERIES)
    if show_predicted and "predicted_lst_c" in data.columns:
        predicted = _finite_records(data, "predicted_lst_c")
        for city, value in zip(data["City"].astype(str), predicted):
            if pd.notna(value):
                records.append({"City": city, "series": PREDICTED_SERIES, "value_c": float(value)})
        if predicted.notna().any():
            series_order.append(PREDICTED_SERIES)
    if not records:
        raise ValueError(
            "comparison_observed_predicted has no finite values for the requested series."
        )
    long = pd.DataFrame(records)
    colors = [OBSERVED_SERIES, PREDICTED_SERIES]
    chart = (
        alt.Chart(long)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("City:N", title=None, sort=city_order),
            xOffset=alt.XOffset("series:N", sort=series_order),
            y=alt.Y("value_c:Q", title="LST (°C)"),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(
                    domain=colors,
                    range=["#0f766e", "#c2410c"],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("City:N", title="City"),
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("value_c:Q", title="LST (°C)", format=".2f"),
            ],
        )
        .properties(title=title)
    )
    return _style(chart, height)


def comparison_predictor_bars(
    frame: pd.DataFrame,
    feature: str,
    *,
    title: str | None = None,
    height: int = 240,
) -> alt.Chart:
    """Vertical bars for one predictor across cities, with its own unit axis.

    A separate chart is used for each predictor so incompatible units are
    never mixed or standardized.  Missing/non-finite values are omitted, not
    plotted as zero.
    """
    if feature not in cfg.FEATURE_INFO:
        raise ValueError(f"Unknown model feature for predictor comparison: {feature!r}")
    if "City" not in frame.columns or "value" not in frame.columns:
        raise ValueError("comparison_predictor_bars requires City and value columns.")
    data = pd.DataFrame(frame).copy()
    data["City"] = data["City"].astype(str)
    values = _finite_records(data, "value")
    keep = values.notna()
    if not bool(keep.any()):
        raise ValueError(
            f"comparison_predictor_bars has no finite values for feature {feature!r}."
        )
    data = data.loc[keep].copy()
    data["value_c"] = values.loc[keep].astype(float)
    city_order = data["City"].drop_duplicates().tolist()
    if "value_label" in data.columns:
        data["value_label"] = data["value_label"].astype(str)
    else:
        data["value_label"] = data["value_c"].map(lambda value: f"{float(value):.3f}")
    info = cfg.FEATURE_INFO[feature]
    if title is None:
        title = f"{feature} — observed city-mean predictor"
    chart = (
        alt.Chart(data)
        .mark_bar(cornerRadius=3, color=cfg.DRIVER_COLORS.get(feature, "#0f766e"))
        .encode(
            x=alt.X("City:N", title=None, sort=city_order),
            y=alt.Y("value_c:Q", title=f"{info['name']} ({info['unit']})"),
            tooltip=[
                alt.Tooltip("City:N", title="City"),
                alt.Tooltip("value_label:N", title=feature),
                alt.Tooltip("value_c:Q", title=feature, format=".4g"),
            ],
        )
        .properties(title=title)
    )
    return _style(chart, height)


def comparison_shap_bars(
    frame: pd.DataFrame,
    *,
    title: str = "Dynamic SHAP contribution comparison",
    height: int = 420,
) -> alt.Chart:
    """Grouped horizontal diverging SHAP bars for two to six cities.

    Features are on the y axis, grouped by city with ``yOffset``.  Bars extend
    left/right from a zero reference rule; colour distinguishes cities while
    the tooltip states the direction relative to the model expected baseline.
    Positive/negative never implies harmful/beneficial and SHAP is non-causal.
    """
    data = pd.DataFrame(frame).copy()
    for column in ("City", "feature", "shap_value_c"):
        if column not in data.columns:
            raise ValueError(
                f"comparison_shap_bars is missing required column {column!r}."
            )
    if data.empty:
        raise ValueError("comparison_shap_bars requires at least one SHAP contribution.")
    data["City"] = data["City"].astype(str)
    data["feature"] = data["feature"].astype(str)
    data["shap_value_c"] = pd.to_numeric(data["shap_value_c"], errors="raise").astype(float)
    cities = data["City"].drop_duplicates().tolist()
    if len(cities) > 6:
        raise ValueError("comparison_shap_bars supports at most six cities.")
    numeric = data["shap_value_c"].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("comparison_shap_bars received a non-finite SHAP contribution.")
    if "value_status" not in data.columns:
        data["value_status"] = "not_reported"
    else:
        data["value_status"] = data["value_status"].fillna("unknown").astype(str)
    if "rank" not in data.columns:
        data["rank"] = np.nan
    if "abs_shap_c" not in data.columns:
        data["abs_shap_c"] = data["shap_value_c"].abs()
    else:
        data["abs_shap_c"] = pd.to_numeric(data["abs_shap_c"], errors="coerce").astype(float)

    feature_order = (
        data.groupby("feature", as_index=False)["abs_shap_c"]
        .max()
        .sort_values(["abs_shap_c", "feature"], ascending=[False, True], kind="mergesort")[
            "feature"
        ]
        .tolist()
    )
    positive_label = "Above model expected baseline (+°C)"
    negative_label = "Below model expected baseline (−°C)"
    data["direction_label"] = np.where(
        data["shap_value_c"] >= 0, positive_label, negative_label
    )
    data["shap_label"] = data["shap_value_c"].map(lambda value: f"{float(value):+.3f} °C")
    color_scale = alt.Scale(
        domain=cities,
        range=[CITY_COMPARISON_PALETTE[index] for index in range(len(cities))],
    )
    bars = (
        alt.Chart(data)
        .mark_bar(cornerRadius=2, size=10)
        .encode(
            x=alt.X(
                "shap_value_c:Q",
                title="SHAP contribution to predicted LST (°C)",
                scale=alt.Scale(zero=True),
                axis=alt.Axis(format="+.1f"),
            ),
            y=alt.Y("feature:N", sort=feature_order, title=None),
            yOffset=alt.YOffset("City:N", sort=cities),
            color=alt.Color(
                "City:N",
                scale=color_scale,
                legend=alt.Legend(title="City", orient="top"),
            ),
            tooltip=[
                alt.Tooltip("City:N", title="City"),
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("shap_value_c:Q", title="SHAP contribution (°C)", format="+.3f"),
                alt.Tooltip("direction_label:N", title="Direction"),
                alt.Tooltip("value_status:N", title="Value status"),
                alt.Tooltip("rank:Q", title="Absolute-SHAP rank", format="d"),
            ],
        )
    )
    zero = (
        alt.Chart(pd.DataFrame({"zero": [0.0]}))
        .mark_rule(color=INK, strokeWidth=1.2)
        .encode(x=alt.X("zero:Q", scale=alt.Scale(zero=True)))
    )
    chart = (bars + zero).properties(title=title)
    return _style(chart, height)
