# Urban Heat AI | Streamlit Community Cloud

This branch runs the six-page dashboard with trained pipelines, live prediction and SHAP explanations. Use Python 3.11 and run `streamlit run dashboard/app.py`. The GIS view uses exported data for all 12 layouts and 30 cities. A cloud session cannot see unsaved edits or updates on a desktop computer.

## Attribution and changes

This deployment includes a cleaned table, model artifacts, evaluation outputs, explanations and maps derived from Md Moniruzzaman, [Global Drivers of Urban Thermal Environments: Integrating Geophysical Surface Dynamics and Explainable Machine Learning Across 30 Diverse Cities](https://doi.org/10.5281/zenodo.19450931), licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Changes include quality flags, row filtering, feature preparation, model fitting, validation, SHAP calculations, city aggregation and cartographic styling. All 30 input CSVs matched the Zenodo distribution. Geographic context comes from [Natural Earth](https://www.naturalearthdata.com/), public domain. No desktop QGIS project or raw source archive is included.

[Original source and rebuild instructions](https://github.com/Thejashree0308/urban-heat-ai/tree/main)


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

## Data and methods

The local archive yielded 85,575 observations and 85,573 modeling rows after cleaning. Seven predictors describe vegetation, built surfaces, water, albedo, elevation, population and built area. The pipeline compares a mean baseline, linear regression, Random Forest and XGBoost with seed 42. SHAP describes model associations and cannot establish the effect of a proposed intervention.

The target measures surface temperature. Air temperature and real-time forecasts are outside scope. London has an unusual temperature distribution that warrants quality review. The CSVs lack sample coordinates, so mapped points show city summaries. Zooming in adds no neighborhood measurements.


## Author

Thejashree B ([Thejashree0308](https://github.com/Thejashree0308))
