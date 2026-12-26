"""Shared layer/style/layout registry for the final Urban Heat QGIS project."""
from __future__ import annotations

from qgis_env import CITIES_GPKG, PRED_GPKG, SPATIAL_GPKG

GROUP_ORDER_TOP_DOWN = [
    "Spatial Analysis",
    "ML Predictions",
    "Built-up Environment",
    "Thermal Analysis",
    "Vegetation",
    "Water and Terrain",
    "City Locations",
    "Basemap",
]

OSM_LAYER_NAME = "OpenStreetMap (contextual basemap)"
COUNTRIES_LAYER_NAME = "Countries - Natural Earth (outlines)"
LOCATIONS_LAYER_NAME = "City locations (30)"

OSM_SOURCE = (
    "crs=EPSG:3857&format&type=xyz&url=https://tile.openstreetmap.org/%7Bz%7D/%7Bx%7D/%7By%7D.png"
    "&zmax=18&zmin=0&http-header:referer="
)

SEQUENTIAL_RAMPS = {
    "ylorrd": ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"],
    "ylorbr": ["#ffffe5", "#fee391", "#fec44f", "#d95f0e", "#662506"],
    "ylgn": ["#ffffcc", "#c2e699", "#78c679", "#31a354", "#006837"],
    "blues": ["#eff3ff", "#bdd7e7", "#6baed6", "#3182bd", "#08519c"],
    "greys": ["#f7f7f7", "#d9d9d9", "#969696", "#525252", "#252525"],
    "terrain": ["#f1f5e8", "#c7d59f", "#d8c08a", "#b8874b", "#7a4f01"],
    "purples": ["#fcfbfd", "#efedf5", "#bcbddc", "#807dba", "#3f007d"],
    "bupu": ["#edf8fb", "#bfd3e6", "#9ebcda", "#8c6bb1", "#810f7c"],
    "oranges": ["#fff5eb", "#fdd0a2", "#fdae6b", "#e6550d", "#7f2704"],
    "diverging": ["#2166ac", "#67a9cf", "#f7f7f7", "#ef8a62", "#b2182b"],
    "puor": ["#b35806", "#f1a340", "#f7f7f7", "#998ec3", "#542788"],
}

COMMON_FOOTER = {
    "source": "Global Drivers of Urban Thermal Environments (Zenodo record 19450931). Static sample snapshot; the source provides no per-city acquisition dates.",
    "basemap": "© OpenStreetMap contributors (ODbL) for the contextual XYZ layer; Natural Earth 1:110m admin-0 countries (public domain).",
    "locations": "Natural Earth 10m populated places matched by name + ISO-3 code (30/30 matched, one candidate each; 0 unmatched, 0 ambiguous).",
}

# Every thematic layer used in the project. 'gpkg' selects the canonical source file.
THEMES = [
    # ---------------- Spatial Analysis ----------------
    dict(
        key="lst_distribution", group="Spatial Analysis", layer_name="Mean LST distribution (°C)", gpkg=SPATIAL_GPKG, source_layer="city_spatial_analysis",
        field="lst_mean", ramp="ylorrd", decimals=1, size=4.2, labels=True, visible=False, qml="final_lst_distribution.qml",
        legend_title="Mean LST (°C) - 5 Jenks classes",
        layout="LST_Distribution_Map", output_base="Urban_Heat_LST_Distribution_Map",
        title="Spatial Distribution of City-Mean Land Surface Temperature",
        subtitle="High and low observed city-mean LST (°C), 30 cities, 5 Jenks classes - exploratory city-level view",
        method="Method: city mean of cleaned sampled pixels (410-3,000 pixels per city); 5 data-derived Jenks classes. Class breaks describe values, not administrative heat-risk categories.",
        reading="Ranking: hottest city Riyadh 52.6 °C; coolest London 5.0 °C. Top 5: Riyadh, Tokyo, Madrid, Los Angeles, Cairo. Bottom 5: London, Berlin, Moscow, Rio de Janeiro, Lagos.",
    ),
    # NOTE: Exploratory Local Moran Ii was computed in outputs/spatial_analysis/local_moran.csv,
    # but no city reached BH-FDR q < 0.05 (min q = 0.16 for LST, 0.24 for bias), so per the
    # pre-specified rule no local Moran map/layer is produced.
    # ---------------- ML Predictions ----------------
    dict(
        key="predicted_lst", group="ML Predictions", layer_name="Predicted mean LST (OOF, °C)", gpkg=PRED_GPKG, source_layer="city_predictions",
        field="pred_mean_oof_c", ramp="ylorrd", decimals=1, size=4.2, labels=True, visible=False, qml="final_predicted_lst.qml",
        legend_title="Predicted LST (°C) - GroupKFold OOF",
        layout="Predicted_LST_Map", output_base="Urban_Heat_Predicted_LST_Map",
        title="Predicted City-Mean Land Surface Temperature (Out-of-Fold)",
        subtitle="XGBoost GroupKFold out-of-fold predictions (unseen-city validation) - PREDICTED, not observed LST",
        method="Method: mean of pixel-level XGBoost GroupKFold out-of-fold predictions within each city (transfer model; 24 training cities across folds; every city predicted when held out). City-level prediction only; not a pixel map.",
        reading="Provenance: xgboost_group.joblib, 5-fold GroupKFold OOF predictions averaged per city. Positive bias means predicted > observed. Compare with the separate Observed LST map; the two are not interchangeable.",
    ),
    dict(
        key="prediction_error", group="ML Predictions", layer_name="Prediction bias - pred minus obs (°C)", gpkg=PRED_GPKG, source_layer="city_predictions",
        field="bias_c", ramp="diverging", decimals=1, size=4.2, labels=True, visible=False, qml="final_prediction_bias.qml",
        legend_title="Bias (°C): predicted − observed",
        layout="Prediction_Error_Map", output_base="Urban_Heat_Prediction_Error_Map",
        title="City-Level Prediction Error: Bias (Predicted minus Observed LST)",
        subtitle="GroupKFold out-of-fold mean bias (°C) - red = overestimation; blue = underestimation",
        method="Method: bias_c = mean predicted OOF LST minus mean observed LST (°C), from pixel-level GroupKFold OOF predictions. Positive = model overestimates; negative = model underestimates.",
        reading="Largest overestimation: London (+28.8 °C). Largest underestimation: Tokyo (−12.9 °C). City-mean MAE = 5.48 °C; Pearson r = 0.60 (0.72 without London).",
    ),
    dict(
        key="prediction_rmse", group="ML Predictions", layer_name="Prediction RMSE (OOF, °C)", gpkg=PRED_GPKG, source_layer="city_predictions",
        field="rmse_c", ramp="oranges", decimals=1, size=4.0, labels=True, visible=False, qml="final_prediction_rmse.qml",
        legend_title="City-level OOF RMSE (°C)",
        layout="Prediction_RMSE_Map", output_base="Urban_Heat_Prediction_RMSE_Map",
        title="City-Level Prediction Error: Out-of-Fold RMSE",
        subtitle="Within-city RMSE of pixel-level out-of-fold residuals (°C) - lower is better",
        method="Method: sqrt(mean((predicted OOF − observed)^2)) across sampled pixels within each city; GroupKFold OOF predictions. City-level error summary only.",
        reading="RMSE ranges from 4.2 °C (Seoul) to 29.6 °C (London). All values use the saved XGBoost GroupKFold OOF predictions; random-split metrics are reported separately in Phase 5.",
    ),
    # ---------------- Built-up Environment ----------------
    dict(
        key="ndbi_mean", group="Built-up Environment", layer_name="Mean NDBI (index)", gpkg=CITIES_GPKG, source_layer="city_master",
        field="ndbi_mean", ramp="ylorbr", decimals=3, size=4.0, labels=True, visible=False, qml="final_ndbi_mean.qml",
        legend_title="Mean NDBI (index)",
        layout="NDBI_Map", output_base="Urban_Heat_NDBI_Map",
        title="Urban Built-up Intensity: Mean Normalized Difference Built-up Index",
        subtitle="City-mean NDBI (dimensionless index) across 30 cities - 5 Jenks classes",
        method="Method: city mean of pixel-level NDBI from the cleaned table; NDBI is a dimensionless spectral index (higher values indicate more built-up / impervious surfaces). City-level aggregate only.",
        reading="NDBI city means range from −0.134 (Berlin) to +0.040 (Riyadh). NDBI is not a physical temperature; associations with LST are exploratory and non-causal.",
    ),
    dict(
        key="built_fraction_ratio_mean", group="Built-up Environment", layer_name="Mean built-up fraction (0-1)", gpkg=CITIES_GPKG, source_layer="city_master",
        field="built_fraction_ratio_mean", ramp="bupu", decimals=3, size=3.8, labels=True, visible=False, qml="final_built_fraction.qml",
        legend_title="Mean built-up fraction (0-1)",
        layout="Built_Fraction_Map", output_base="Urban_Heat_Built_Fraction_Map",
        title="Built-up Surface Fraction: City Means",
        subtitle="Derived from GHSL built surface area (0-10,000 m² per 100 m cell) divided by 10,000 - 5 Jenks classes",
        method="Method: city mean of Built_Fraction_ratio = raw Built_Fraction / 10,000 (0 = no built surface, 1 = fully built 100 m cell), derived in Phase 3 from the GHSL definition and observed 0-10,000 range.",
        reading="City means range from 0.077 (Mumbai) to 0.312 (Tokyo). The raw source column is built surface area in m² per 100 m cell, not a fraction; the ratio conversion is justified in the Phase 3 data-quality report.",
    ),
    dict(
        key="pop_density_mean", group="Built-up Environment", layer_name="Mean population count per cell (source)", gpkg=CITIES_GPKG, source_layer="city_master",
        field="pop_density_mean", ramp="purples", decimals=1, size=3.8, labels=True, visible=False, qml="final_pop_density.qml",
        legend_title="Population count per 100 m cell",
        layout="Pop_Density_Map", output_base="Urban_Heat_Pop_Density_Map",
        title="Population Density: Mean Count per 100 m Cell",
        subtitle="GHSL GHS_POP per-cell population count on a 100 m grid (source scale; NOT persons/km²) - 5 Jenks classes",
        method="Method: city mean of cleaned per-cell population counts (GHS_POP band 0, 100 m grid). GHSL −200 no-data sentinel converted to NaN and flagged in Phase 3; mean uses available non-missing cells.",
        reading="Source scale is a per-cell count, not persons/km² despite the supplied column name. City means range 20.5-152.5; 5,693 of 85,575 rows (6.7%) were flagged missing. Interpret units with caution.",
    ),
    # ---------------- Thermal Analysis ----------------
    dict(
        key="lst_mean", group="Thermal Analysis", layer_name="Mean LST (°C) - city means", gpkg=CITIES_GPKG, source_layer="city_master",
        field="lst_mean", ramp="ylorrd", decimals=1, size=4.2, labels=True, visible=False, qml="final_lst_mean.qml",
        legend_title="Mean LST (°C)",
        layout="LST_World_Map", output_base="Urban_Heat_LST_World_Map",
        title="Global Urban Land Surface Temperature (LST): City Means",
        subtitle="Observed city-mean LST (°C) across 30 cities - 5 Jenks classes; land surface temperature, not air temperature",
        method="Method: city mean of cleaned sampled pixel LST values (n = 410-3,000 per city; 2 LST-fill rows excluded); 5 data-derived Jenks natural-break classes. LST is land surface temperature, not air temperature.",
        reading="Observed LST city means range from 5.0 °C (London) to 52.6 °C (Riyadh). Values are city-level aggregates of sampled pixels; the raw CSV has no pixel coordinates, so no raster or neighbourhood map is shown.",
    ),
    dict(
        key="lst_anomaly", group="Thermal Analysis", layer_name="LST anomaly (°C) - city means", gpkg=CITIES_GPKG, source_layer="city_master",
        field="lst_anomaly", ramp="diverging", decimals=1, size=3.8, labels=True, visible=False, qml="final_lst_anomaly.qml",
        legend_title="Mean LST anomaly (°C)", layout=None, output_base=None,
    ),
    # ---------------- Vegetation ----------------
    dict(
        key="ndvi_mean", group="Vegetation", layer_name="Mean NDVI (index)", gpkg=CITIES_GPKG, source_layer="city_master",
        field="ndvi_mean", ramp="ylgn", decimals=3, size=4.0, labels=True, visible=False, qml="final_ndvi_mean.qml",
        legend_title="Mean NDVI (index)",
        layout="NDVI_Map", output_base="Urban_Heat_NDVI_Map",
        title="Urban Vegetation: Mean Normalized Difference Vegetation Index",
        subtitle="City-mean NDVI (dimensionless index) across 30 cities - 5 Jenks classes",
        method="Method: city mean of pixel-level NDVI from the cleaned table; NDVI is a dimensionless spectral index (higher values indicate more green vegetation). City-level aggregate only.",
        reading="NDVI city means range from 0.033 (Buenos Aires) to 0.270 (Seoul). These are built-up urban samples with low overall greenness; NDVI is not a direct measure of cooling.",
    ),
    # ---------------- Water and Terrain ----------------
    dict(
        key="mndwi_mean", group="Water and Terrain", layer_name="Mean MNDWI (index)", gpkg=CITIES_GPKG, source_layer="city_master",
        field="mndwi_mean", ramp="blues", decimals=3, size=3.9, labels=True, visible=False, qml="final_mndwi_mean.qml",
        legend_title="Mean MNDWI (index)",
        layout="MNDWI_Map", output_base="Urban_Heat_MNDWI_Map",
        title="Surface Water: Mean Modified Normalized Difference Water Index",
        subtitle="City-mean MNDWI (dimensionless index) across 30 cities - 5 Jenks classes",
        method="Method: city mean of pixel-level MNDWI from the cleaned table; MNDWI is a dimensionless spectral index (higher values indicate more open water). City-level aggregate only.",
        reading="MNDWI city means range from −0.204 (Madrid) to −0.023 (Mumbai). All city means are negative; relative differences reflect sampled water fraction, not flood risk.",
    ),
    dict(
        key="albedo_mean", group="Water and Terrain", layer_name="Mean albedo (0-1)", gpkg=CITIES_GPKG, source_layer="city_master",
        field="albedo_mean", ramp="greys", decimals=3, size=3.9, labels=True, visible=False, qml="final_albedo_mean.qml",
        legend_title="Mean albedo (0-1)",
        layout="Albedo_Map", output_base="Urban_Heat_Albedo_Map",
        title="Surface Reflectance: Mean Albedo",
        subtitle="City-mean albedo (dimensionless, clipped to 0-1) across 30 cities - 5 Jenks classes",
        method="Method: city mean of albedo after Phase 3 clipping to the physical range [0, 1]; 465 adjusted rows (458 below 0, 7 above 1) are flagged Albedo_out_of_range in the cleaned table.",
        reading="Albedo city means range from 0.076 (Toronto) to 0.313 (Riyadh). Higher albedo means more reflected solar radiation; the raw data contain values outside the physical range that were clipped.",
    ),
    dict(
        key="dem_mean", group="Water and Terrain", layer_name="Mean elevation DEM (m)", gpkg=CITIES_GPKG, source_layer="city_master",
        field="dem_mean", ramp="terrain", decimals=0, size=3.9, labels=True, visible=False, qml="final_dem_mean.qml",
        legend_title="Mean elevation (m)",
        layout="DEM_Map", output_base="Urban_Heat_DEM_Map",
        title="Urban Terrain: Mean Elevation (DEM)",
        subtitle="City-mean digital elevation model (metres above datum) across 30 cities - 5 Jenks classes",
        method="Method: city mean of pixel-level DEM (metres) from the cleaned table; 5 data-derived Jenks classes. Distribution is right-skewed with most cities at low elevation.",
        reading="DEM city means range from 5 m (Shanghai) to 2,352 m (Mexico City). Elevation is a geographic context variable and not a direct measure of urban heat.",
    ),
]

THEME_BY_KEY = {t["key"]: t for t in THEMES}

LAYOUT_THEMES = [t for t in THEMES if t.get("layout")]

# Maps that also carry the base city-locations layer? No: thematic layers have their own labels and symbols.
CITY_LOCATIONS_KEY = "__city_locations__"
