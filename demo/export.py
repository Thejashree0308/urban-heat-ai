"""Run from a rebuilt project root. Write only rounded city and model summaries."""
import json
from pathlib import Path
import geopandas as gpd
import pandas as pd

out = Path(__file__).parent
ml = Path("outputs/ml_results")
cities = pd.read_csv(ml/"city_ml_integration.csv").sort_values("City")
fields = "City n latitude longitude lst_mean pred_mean bias_c rmse_c albedo_mean ndvi_mean ndbi_mean mndwi_mean dem_mean".split()
assert len(cities) == cities.City.nunique() == 30 and cities.n.sum() == 85573
assert (cities.pred_mean - cities.lst_mean - cities.bias_c).abs().max() < 1e-6
assert cities[fields].notna().all().all()
def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=5))
models = pd.read_csv(ml/"groupkfold_summary.csv").merge(
    pd.read_csv(ml/"model_comparison_random.csv")[["model","rmse"]], on="model", validate="one_to_one")
assert len(models) == 4
shap = pd.read_csv(ml/"shap_global_importance.csv")
assert len(shap) == 7
world = gpd.read_file("data/spatial/raw/ne_110m_admin_0_countries/ne_110m_admin_0_countries.shp").to_crs(4326)
paths = []
for shape in world.geometry.simplify(.35):
    for poly in getattr(shape,"geoms",[shape]):
        paths.append("M"+" ".join(f"{x+180:.2f},{90-y:.2f}" for x,y in poly.exterior.coords)+"Z")
summary = dict(cities=records(cities[fields]), models=records(models[["model","rmse_mean","rmse_std","rmse"]]),
               shap=records(shap[["feature","mean_abs_shap"]]), land="".join(paths))
(out/"results.json").write_text(json.dumps(summary,allow_nan=False,separators=(",",":")),encoding="utf8")
