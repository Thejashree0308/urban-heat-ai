# ML + GIS Integration Report — Urban Heat AI

**Phase 8 output**

- Grid unit: **city** (30 points), never individual sampled pixels
- Predictions: **GroupKFold out-of-fold XGBoost** (30 cities)
- Explanations: **7,500 rows** sampled up to 250 per city, seed 42
- Geometry: Natural Earth city points + 110m country outlines (public domain)
- QGIS: 3.44.15 LTR

> `bias_c`, `mae_c` and `rmse_c` are honest unseen-city scores from GroupKFold. `driver_transfer` is SHAP for the saved transfer model, which was trained on 24 cities. The two are complementary, not the same model. SHAP is an attribution of model behaviour, not physical causation.

---

## 1. What was joined

| Input | Source | Use |
|---|---|---|
| Cleaned pixel table | Phase 3 | city means, feature means |
| GroupKFold OOF predictions | Phase 5 | bias, MAE, RMSE, R² |
| Saved XGBoost pipelines | Phase 5 | per-city SHAP drivers |
| City coordinates | Phase 7 / Natural Earth | point geometry |
| Country outlines | Phase 7 / Natural Earth | basemap |

---

## 2. City-mean calibration

- Pearson **r = 0.60** (p = 0.001); Spearman ρ = 0.60.
- City-mean MAE = **5.48 °C**; mean bias = -0.25 °C.
- OLS slope of predicted on observed = 0.28 (intercept 24.93); a slope below 1 indicates regression toward the global mean, expected for a transfer model.
- **Excluding London:** Pearson r = 0.72, slope = 0.42, city-mean MAE = 4.68 °C. London's cloud-contaminated LST flattens the all-city slope and inflates the error.
- Largest absolute city bias: **London** (28.8 °C).

Largest absolute city biases:
| City | lst_mean | pred_mean | bias_c | rmse_c |
|---|---|---|---|---|
| London | 5.018 | 33.820 | 28.802 | 29.606 |
| Tokyo | 47.638 | 34.764 | -12.874 | 14.300 |
| Moscow | 25.386 | 35.572 | 10.186 | 11.236 |
| Dubai | 44.446 | 35.609 | -8.837 | 10.035 |
| Los Angeles | 44.937 | 36.299 | -8.639 | 10.958 |
| Delhi | 41.687 | 34.489 | -7.197 | 8.073 |

Within-city R² is stored in the CSV. It becomes strongly negative when a city's predicted mean is displaced (e.g., London), so it is reported as a diagnostic rather than used as a ranking.

---

## 3. Integrated city table

| City | n | lst_mean | pred_mean | bias_c | rmse_c | driver_transfer | driver_transfer_share | driver_random | driver_agreement | model_seen_city |
|---|---|---|---|---|---|---|---|---|---|---|
| Bangkok | 2759 | 43.715 | 37.328 | -6.386 | 8.496 | NDBI | 0.247 | NDBI | True | True |
| Berlin | 2992 | 19.501 | 26.060 | 6.559 | 11.037 | NDBI | 0.297 | NDBI | True | True |
| Buenos Aires | 2998 | 30.240 | 33.953 | 3.713 | 5.823 | MNDWI | 0.313 | MNDWI | True | True |
| Cairo | 3000 | 44.935 | 40.740 | -4.195 | 6.369 | NDBI | 0.382 | NDBI | True | True |
| Chicago | 2998 | 30.999 | 36.285 | 5.286 | 6.739 | MNDWI | 0.301 | MNDWI | True | True |
| Delhi | 2998 | 41.687 | 34.489 | -7.197 | 8.073 | DEM | 0.464 | DEM | True | True |
| Dhaka | 2310 | 35.713 | 32.280 | -3.433 | 5.311 | NDBI | 0.253 | NDBI | True | True |
| Dubai | 2998 | 44.446 | 35.609 | -8.837 | 10.035 | NDBI | 0.296 | MNDWI | False | True |
| Istanbul | 2998 | 32.846 | 32.040 | -0.807 | 6.324 | MNDWI | 0.259 | MNDWI | True | False |
| Jakarta | 2994 | 34.650 | 36.711 | 2.061 | 6.187 | NDBI | 0.268 | NDBI | True | False |
| Johannesburg | 2937 | 31.903 | 36.620 | 4.717 | 5.789 | NDBI | 0.237 | DEM | False | True |
| Lagos | 3000 | 27.969 | 32.763 | 4.794 | 9.163 | NDBI | 0.246 | MNDWI | False | True |
| London | 2996 | 5.018 | 33.820 | 28.802 | 29.606 | NDBI | 0.320 | NDBI | True | True |
| Los Angeles | 3000 | 44.937 | 36.299 | -8.639 | 10.958 | NDBI | 0.248 | NDBI | True | True |
| Madrid | 3000 | 46.000 | 48.053 | 2.053 | 4.276 | DEM | 0.339 | DEM | True | True |
| Manila | 2999 | 28.532 | 31.534 | 3.002 | 7.529 | MNDWI | 0.253 | MNDWI | True | False |
| Mexico City | 3000 | 38.125 | 33.207 | -4.918 | 6.737 | NDBI | 0.319 | NDBI | True | True |
| Moscow | 2600 | 25.386 | 35.572 | 10.186 | 11.236 | NDBI | 0.307 | NDBI | True | False |
| Mumbai | 3000 | 35.469 | 31.733 | -3.736 | 6.353 | MNDWI | 0.309 | MNDWI | True | True |
| Nairobi | 2992 | 36.495 | 32.795 | -3.700 | 4.722 | NDBI | 0.288 | NDBI | True | True |
| New York | 2998 | 36.151 | 36.112 | -0.039 | 4.451 | NDBI | 0.242 | NDBI | True | True |
| Paris | 2998 | 36.155 | 33.093 | -3.062 | 6.531 | NDBI | 0.317 | NDBI | True | True |
| Rio de Janeiro | 2983 | 25.587 | 31.750 | 6.164 | 7.641 | MNDWI | 0.271 | MNDWI | True | True |
| Riyadh | 3000 | 52.614 | 45.871 | -6.743 | 7.181 | NDBI | 0.326 | DEM | False | False |
| Sao Paulo | 2999 | 42.914 | 37.243 | -5.671 | 6.720 | DEM | 0.369 | DEM | True | True |
| Seoul | 410 | 35.380 | 33.820 | -1.560 | 4.221 | NDBI | 0.349 | NDBI | True | True |
| Shanghai | 2997 | 31.834 | 32.904 | 1.070 | 6.152 | MNDWI | 0.239 | MNDWI | True | True |
| Sydney | 2998 | 32.901 | 30.326 | -2.575 | 5.751 | MNDWI | 0.268 | MNDWI | True | False |
| Tokyo | 3000 | 47.638 | 34.764 | -12.874 | 14.300 | NDBI | 0.269 | NDBI | True | True |
| Toronto | 2621 | 29.355 | 27.684 | -1.671 | 5.470 | MNDWI | 0.329 | MNDWI | True | True |

`model_seen_city` is true when the city was in the transfer model's training set. The six false cities are the honest unseen-city cases.

---

## 4. Drivers by city

Dominant transfer-model feature (count of cities):

| feature | cities |
|---|---|
| NDBI | 18 |
| MNDWI | 9 |
| DEM | 3 |

The random-split and transfer models pick the **same dominant feature in 26/30 cities** (87%). All four disagreements are close calls: in each city the two candidate features are within about 0.03 share of each other, so the ranking is not treated as a hard label.

`driver_transfer_direction` is the sign of the city-mean SHAP. In a nonlinear model it can differ from the global trend; the feature identity is the more robust signal.

### SHAP heatmap

![SHAP share by city](../maps/phase8_shap_city_heatmap.png)

Each row sums to 1.0; colour is the share of that city's total mean |SHAP|. Rows are grouped by dominant feature.

---

## 5. Spatial structure of prediction bias

Exploratory Moran's I on city bias with **k = 4** nearest neighbours and 999 permutations:

| sample | n | moran_i | p_sim | median_nearest_km |
|---|---|---|---|---|
| all cities | 30 | 0.182 | 0.077 | 1161.533 |
| without London | 29 | 0.113 | 0.357 | 1161.533 |

Positive I means nearby cities have more similar bias. The estimate is exploratory: 30 city centroids are not independent sampling units, and London is a strong single-city outlier. The without-London row is the sensitivity check.

![Bias map](../maps/phase8_map_bias.png)

---

## 6. Driver map and ecological view

![Dominant driver map](../maps/phase8_map_driver.png)

City-mean NDBI and LST are correlated at the ecological level (Pearson r = 0.62, p < 0.001, n = 30). This is a between-city association, not a within-city effect and not a causal estimate.

![NDBI vs LST](../maps/phase8_ndbi_vs_lst.png)

![Calibration](../maps/phase8_calibration.png)

---

## 7. Deliverables

| Path | Content |
|---|---|
| `qgis/layers/city_ml_integration.gpkg` | 30-city integrated layer |
| `qgis/projects/urban_heat_phase8.qgz` | QGIS project with bias/driver/RMSE styles |
| `qgis/styles/city_integration_*.qml` | Reusable QGIS styles |
| `outputs/maps/city_ml_integration.geojson` | Dashboard-ready city layer |
| `outputs/ml_results/city_ml_integration.csv` | Integrated attribute table |
| `outputs/ml_results/city_shap_by_city.csv` | Long per-city SHAP table |
| `outputs/maps/phase8_map_bias.png` | Signed city bias map |
| `outputs/maps/phase8_map_driver.png` | Dominant SHAP feature map |
| `outputs/maps/phase8_calibration.png` | Observed vs predicted city means |
| `outputs/maps/phase8_shap_city_heatmap.png` | City × feature SHAP shares |
| `outputs/maps/phase8_ndbi_vs_lst.png` | City-level NDBI–LST association |

QGIS project generated: **yes**.

SHAP base values: random model 35.00 °C; transfer model 35.08 °C. Maximum additivity error: random 6.10e-05 °C, transfer 6.48e-05 °C.

---

## 8. Limitations

1. Everything is a **city-level** join; the raw rows have no coordinates, so no pixel or neighbourhood map is possible.
2. City centroids are not the true extent of each city's sample. The ecological fallacy applies.
3. Error metrics come from GroupKFold fold models; SHAP comes from the single saved transfer model trained on 24 cities. They answer different questions and need not reconstruct each other.
4. SHAP explains the fitted model, not the physics of urban heat. Correlations are not causal effects.
5. London's cloud-contaminated LST drives the largest bias and strongly influences the spatial statistic; the without-London row is reported.
6. Moran's I with 30 city centroids and k = 4 neighbours is exploratory and should not be over-interpreted.
7. Seoul has only 410 sampled pixels, so its city metrics are less stable.
8. LST is land surface temperature, not air temperature.

---

## 9. Reproduce

```powershell
# Run from repository root
.\.venv\Scripts\Activate.ps1
python -m src.integration
```

This assumes Phases 3, 5 and 7 have already produced the cleaned table, OOF predictions and city locations. The script is deterministic (seed 42) and rebuilds the QGIS project when QGIS is installed.
