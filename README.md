# Urban Heat AI

**[Live Dashboard](https://urban-heat-ai-thejashree.streamlit.app/)**

How well can a model estimate land surface temperature in a city it has never seen? This project compares four models across 30 cities and connects prediction errors and SHAP explanations to interactive QGIS layers in a six-page Streamlit dashboard.

## Workflow

```mermaid
flowchart TD
    A[Raw CSV files from 30 cities] --> B[Quality checks and preprocessing]
    B --> C[Train models and evaluate with random and city-grouped splits]
    C --> D[Predictions and SHAP explanations]
    D --> E[City summaries and QGIS maps]
    D --> F[Streamlit dashboard]
    E --> F
```

## Results

| Evaluation | Best model by RMSE | RMSE | Mean baseline RMSE |
| --- | --- | ---: | ---: |
| Random 80/20 split | Random Forest | 6.68 °C | 11.42 °C |
| Five folds grouped by city | XGBoost | 9.16 ± 2.83 °C | 11.69 °C |

The random split includes samples from the same cities on both sides. Grouping by city better represents transfer to new locations. The spread is the standard deviation across folds. Random Forest achieved an R-squared of 0.658 on the random split. Training writes the comparison tables to `outputs/ml_results/model_comparison_random.csv` and `outputs/ml_results/groupkfold_summary.csv`.

## QGIS map gallery

These four layouts from `urban_heat_final.qgz` show the same 30 cities. Each marker represents a city average. QGIS groups the values into five classes using Jenks natural breaks.

### Land surface temperature

![Mean land surface temperature in degrees Celsius across 30 cities](docs/qgis/LST_World.png)

### Prediction bias

Subtracting observed temperature from predicted temperature shows where the model runs warm or cool. Moscow has the largest positive bias, while Riyadh is underestimated.

![City prediction bias in degrees Celsius, with Moscow in the highest class](docs/qgis/Prediction_Error.png)

<details>
<summary>Vegetation and surface reflectance maps</summary>

**Vegetation cover** · Higher NDVI values appear in darker green.

![Mean normalized difference vegetation index by city](docs/qgis/NDVI.png)

**Surface reflectance** · Higher albedo indicates that a surface reflects a larger fraction of incoming sunlight.

![Mean albedo across the same 30 cities](docs/qgis/Albedo.png)

</details>

City data from [Md Moniruzzaman](https://doi.org/10.5281/zenodo.19450931) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), cleaned, aggregated, modeled and styled for these maps. Country outlines from [Natural Earth](https://www.naturalearthdata.com/).

## Data and methods

The local archive yielded 85,575 observations and 85,573 modeling rows after cleaning. Seven predictors describe vegetation, built surfaces, water, albedo, elevation, population and built area. The pipeline compares a mean baseline, linear regression, Random Forest and XGBoost with seed 42. SHAP describes model associations and cannot establish the effect of a proposed intervention.

The target measures surface temperature. Air temperature and real-time forecasts are outside scope. London has an unusual temperature distribution that warrants quality review. The CSVs lack sample coordinates, so mapped points show city summaries. Zooming in adds no neighborhood measurements.

## Rebuild on Windows

This source release requires generated data, local models and GIS exports before the dashboard can display results. Use a new working copy because the build writes models, reports and maps.

1. Install Python 3.10 and QGIS 3.44 LTR with its Python launcher under Program Files. The dashboard uses the Windows QGIS runtime separately from the virtual environment.
2. Download [Data_and_Code_Urban_Heat.zip](https://zenodo.org/records/19450931) from Md Moniruzzaman's *Global Drivers of Urban Thermal Environments* record. Review its terms. Place the 30 `City_*.csv` files and `GEE_Codes.txt` directly in `data/raw/`. Keep the original filenames. The dataset and its Earth Engine code are excluded from this repository.
3. From the repository root in PowerShell, run the following. The GIS stage downloads Natural Earth data on first use.

```powershell
py -3.10 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m src.verify_environment
foreach ($stage in "data_loader","data_quality","feature_analysis","modeling","explainability","geospatial","integration") {
    & $py -m "src.$stage"
    if ($LASTEXITCODE) { throw "Failed at $stage" }
}
```

4. Preserve the two newly built intermediate QGIS projects and their styles as the local validation baseline. Run this once before the final GIS build. If either project is missing, check the QGIS LTR installation and the geospatial and integration logs.

```powershell
$baseline = "qgis/_backup/baseline_local"
if (Test-Path $baseline) { throw "Existing baseline found. Keep it for validation." }
New-Item -ItemType Directory -Path "$baseline/styles" -Force
Copy-Item qgis/projects/urban_heat_phase7.qgz,qgis/projects/urban_heat_phase8.qgz $baseline -ErrorAction Stop
Copy-Item qgis/styles/city_*.qml "$baseline/styles" -ErrorAction Stop
& $py qgis/scripts/run_all.py
```

5. After a successful build, run the checks and launch the dashboard.

```powershell
& $py -m unittest discover -s tests
& $py dashboard/check_dashboard.py
& $py -m streamlit run dashboard/app.py
```

The checks use generated artifacts. The reported metrics come from the development workspace. Full retraining and GIS regeneration from an empty clone have not been verified.

## Dashboard walkthrough

- **Overview** shows the 30-city thermal map. **City Explorer** lets you examine city values and prediction scenarios.
- **AI Explainability** shows feature contributions. Use **City Comparison** to compare the same indicators across locations.
- In **GIS Explorer**, choose **Surface Reflectance (Mean Albedo)** under **Published layout**. Pan, zoom and hover over a city. PyQGIS reads the graduated city layer from `Albedo_Map` in `qgis/projects/urban_heat_final.qgz`. The view checks for saved project and local layer changes every ten seconds. Unsaved edits stay in QGIS. Published PNG and PDF downloads reflect the last export.
- **Model Evaluation** compares prediction errors. Start with the city-grouped results for transfer questions.

## Sources and reuse

- [Dataset and extraction code, DOI 10.5281/zenodo.19450931](https://doi.org/10.5281/zenodo.19450931). Input products include Landsat, SRTM and European Commission JRC GHSL. See [the data dictionary](docs/data_dictionary.md) and the source record for definitions and terms.
- [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/) supplies public-domain boundaries and populated places. Online basemaps use [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) and [CARTO](https://carto.com/attributions) where selected.
- Python dependencies are listed in `requirements.txt`. QGIS and third-party packages retain their own licenses and are installed separately.

## Author

Thejashree B ([Thejashree0308](https://github.com/Thejashree0308))
