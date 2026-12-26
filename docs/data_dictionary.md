# Urban Heat AI - Data Dictionary

## Dataset Overview

- Observations: 85,575
- Cities: 30
- Variables: 9

## Variable Descriptions

| Variable | Description | Unit | Role |
|---|---|---|---|
| LST | Land Surface Temperature | Degrees Celsius | Target variable |
| NDVI | Normalized Difference Vegetation Index | Dimensionless index | Predictor |
| NDBI | Normalized Difference Built-up Index | Dimensionless index | Predictor |
| MNDWI | Modified Normalized Difference Water Index | Dimensionless index | Predictor |
| Albedo | Surface reflectance / Albedo | Dimensionless | Predictor |
| DEM | Digital Elevation Model | Meters | Predictor |
| Pop_Density | Population density | Verify source metadata | Predictor |
| Built_Fraction | Built-up fraction | Verify original GEE encoding | Predictor |
| City | Source city name | Categorical | Grouping variable |

## Dataset Source

Zenodo - Global Drivers of Urban Thermal Environments

https://zenodo.org/records/19450931

## Important Notes

- LST represents land surface temperature, not air temperature.
- City is derived from the source filename.
- Original city CSV files do not contain latitude/longitude coordinates.
- Built_Fraction encoding must be interpreted using original GEE documentation.
- Population density units must be verified against source metadata.
- No cleaning or feature transformations were performed during ingestion.