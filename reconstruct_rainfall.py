"""
Reconstruct daily rainfall at locations without (complete) gauge records
(Dar El Caid, Station 11; Douira, Station 12 before 2013) with a final
correction model saved by bias_correction.py (LightGBM, daily scale, in the study).

The input workbook must contain, for each day and location, the columns
Date, ID and the predictors of the model (Z, Longitude W, Latitude N, Tmin,
Tmax, u, v, pressure, P ERA5, P CHIRPS, P GPM).

Usage:
    python reconstruct_rainfall.py --model results_correction/final_model_LGBM_daily.joblib \
                                   --data stations_11_12_predictors.xlsx --output reconstructed.xlsx
"""
import argparse
import numpy as np
import pandas as pd
import joblib
from bias_correction import prepare

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--output", default="reconstructed_rainfall.xlsx")
a = ap.parse_args()

bundle = joblib.load(a.model)
df, predictors = prepare(pd.read_excel(a.data), bundle["scale"])
assert predictors == bundle["predictors"], "predictor set differs from the trained model"
ok = df[predictors].notna().all(axis=1)
df["P_corrected"] = np.nan
df.loc[ok, "P_corrected"] = bundle["model"].predict(df.loc[ok, predictors].astype(float).values)
df.to_excel(a.output, index=False)
print(f"{ok.sum()} values reconstructed -> {a.output}")
