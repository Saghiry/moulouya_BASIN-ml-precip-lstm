"""
Regional bias correction of gridded precipitation (Sections 2.4.1 and 2.4.2).

One run = one algorithm (Extra Trees, CatBoost or LightGBM) at one temporal
scale (daily, monthly or seasonal). The data of all gauges are pooled.

Steps
 1. Predictors: GPM, ERA5-Land and CHIRPS precipitation; ERA5 Tmin, Tmax,
    u, v, surface pressure; station elevation, latitude, longitude; sine and
    cosine of the day of year (daily), of the month (monthly) or of the
    representative day of the season (seasonal, plus four season indicators).
 2. Random 70/15/15 split (train / validation / test), seed 42, identical
    for all algorithms.
 3. Validation scores (model trained on the 70% training subset).
 4. 10-fold cross-validation on the combined training + validation subsets (85%).
 5. Test scores: model trained on the 85% subset, evaluated on the 15% test
    subset, which is never used for training or tuning.
 6. Leave-one-station-out (LOSO): each station is withheld in turn.
 7. Final model refitted on all samples (used to reconstruct rainfall
    series, see reconstruct_rainfall.py) and its native feature importance,
    normalised to 100 %.

Usage:
    python bias_correction.py --data pooled_correction_dataset.xlsx --model LGBM --scale daily
"""
import argparse, os, random, json, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import KFold, train_test_split
from common import calc_metrics, add_daily_features, add_monthly_features, add_seasonal_features

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED); np.random.seed(SEED); os.environ["PYTHONHASHSEED"] = str(SEED)

# ---------------------------------------------------------------------------
# Hyperparameters (Table 4) - identical at the three temporal scales
# ---------------------------------------------------------------------------
def make_model(name):
    if name == "ET":
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(n_estimators=800, max_depth=30, min_samples_leaf=4,
                                   max_features="sqrt", random_state=SEED, n_jobs=-1)
    if name == "CB":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=1000, depth=6, learning_rate=0.05,
                                 loss_function="RMSE", random_seed=SEED, verbose=0)
    if name == "LGBM":
        from lightgbm import LGBMRegressor
        # subsample=0.8 is set but inactive because subsample_freq=0 (LightGBM default);
        # it is kept so that the fitted models are identical to those of the study.
        return LGBMRegressor(n_estimators=1200, max_depth=-1, learning_rate=0.03, num_leaves=90,
                             subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                             n_jobs=-1, verbose=-1)
    raise ValueError(name)


BASE_PREDICTORS = ["Z", "Longitude W", "Latitude N", "Tmin", "Tmax", "u", "v", "pressure",
                   "P ERA5", "P CHIRPS", "P GPM"]
TARGET = "P Station"
SHEETS = {"daily": "Journalier", "monthly": "Mensuel", "seasonal": "Saisonnier"}


def prepare(df, scale):
    """Add calendar features and return (df, ordered predictor list)."""
    df = df.replace(["ND", " ", ""], np.nan)
    if scale == "daily":
        df, cal = add_daily_features(df); extra = []
    elif scale == "monthly":
        df, cal = add_monthly_features(df); extra = []
    else:
        df, cal, extra = add_seasonal_features(df)
    predictors = cal + BASE_PREDICTORS + extra
    return df, predictors


def native_importance(model, name, predictors):
    imp = np.asarray(model.feature_importances_, dtype=float)   # ET: MDI; CB: PredictionValuesChange; LGBM: split count
    return pd.DataFrame({"Variable": predictors, "Importance_%": 100 * imp / imp.sum()}) \
             .sort_values("Importance_%", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="pooled workbook (build_pooled_dataset.py)")
    ap.add_argument("--model", required=True, choices=["ET", "CB", "LGBM"])
    ap.add_argument("--scale", required=True, choices=["daily", "monthly", "seasonal"])
    ap.add_argument("--outdir", default="results_correction")
    ap.add_argument("--skip_loso", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    tag = f"{a.model}_{a.scale}"

    raw = pd.read_excel(a.data, sheet_name=SHEETS[a.scale])
    df, predictors = prepare(raw.copy(), a.scale)
    df = df.dropna(subset=predictors + [TARGET, "ID"]).reset_index(drop=True)
    X = df[predictors].astype(float).values
    y = df[TARGET].astype(float).values
    st = df["ID"].values
    print(f"[{tag}] samples: {len(df)}  predictors: {len(predictors)}")

    # ---- 70/15/15 split (seed 42, same partition for all algorithms) -------
    idx = np.arange(len(df))
    i_tr, i_tmp = train_test_split(idx, test_size=0.30, random_state=SEED)
    i_va, i_te = train_test_split(i_tmp, test_size=0.50, random_state=SEED)
    i_trva = np.concatenate([i_tr, i_va])
    split = pd.Series("train", index=idx); split[i_va] = "validation"; split[i_te] = "test"

    res = {}
    # ---- validation (selection stage) -------------------------------------
    m = make_model(a.model).fit(X[i_tr], y[i_tr])
    res["Validation"] = pd.DataFrame([{"Subset": "train (70%)", **calc_metrics(y[i_tr], m.predict(X[i_tr]))},
                                      {"Subset": "validation (15%)", **calc_metrics(y[i_va], m.predict(X[i_va]))}])

    # ---- 10-fold CV on the 85% training + validation subset ---------------
    rows = []
    for k, (tr, va) in enumerate(KFold(10, shuffle=True, random_state=SEED).split(i_trva), 1):
        tr, va = i_trva[tr], i_trva[va]
        m = make_model(a.model).fit(X[tr], y[tr])
        rows.append({"Fold": k, "Set": "train", **calc_metrics(y[tr], m.predict(X[tr]))})
        rows.append({"Fold": k, "Set": "validation", **calc_metrics(y[va], m.predict(X[va]))})
    cv = pd.DataFrame(rows)
    res["CV_folds"] = cv
    res["CV_mean"] = cv.drop(columns="Fold").groupby("Set").mean(numeric_only=True).reset_index()

    # ---- test (model trained on the 85% subset) ----------------------------
    m = make_model(a.model).fit(X[i_trva], y[i_trva])
    p_te = m.predict(X[i_te])
    res["Test"] = pd.DataFrame([{"Subset": "test (15%)", **calc_metrics(y[i_te], p_te)}])
    test_pred = df.loc[i_te, ["Date", "ID", TARGET]].assign(P_pred=p_te)

    # ---- LOSO ---------------------------------------------------------------
    if not a.skip_loso:
        rows, loso_pred = [], []
        for s in np.unique(st):
            tr, ts = st != s, st == s
            m = make_model(a.model).fit(X[tr], y[tr])
            p = m.predict(X[ts])
            rows.append({"Station": s, **calc_metrics(y[ts], p)})
            loso_pred.append(df.loc[ts, ["Date", "ID", TARGET]].assign(P_pred=p))
        res["LOSO_stations"] = pd.DataFrame(rows)
        res["LOSO_median"] = res["LOSO_stations"].drop(columns="Station").median(numeric_only=True).to_frame("median").T
        res["LOSO_predictions"] = pd.concat(loso_pred, ignore_index=True)

    # ---- final model on all samples + native importance --------------------
    final = make_model(a.model).fit(X, y)
    res["Importance"] = native_importance(final, a.model, predictors)
    res["Test_predictions"] = test_pred
    joblib.dump({"model": final, "predictors": predictors, "scale": a.scale, "algorithm": a.model},
                os.path.join(a.outdir, f"final_model_{tag}.joblib"))

    with pd.ExcelWriter(os.path.join(a.outdir, f"results_{tag}.xlsx")) as w:
        pd.DataFrame({"item": ["samples", "train", "validation", "test", "predictors"],
                      "value": [len(df), len(i_tr), len(i_va), len(i_te), ", ".join(predictors)]}) \
          .to_excel(w, sheet_name="Info", index=False)
        for name, t in res.items():
            t.to_excel(w, sheet_name=name[:31], index=False)
    print(res["CV_mean"].round(3).to_string()); print(res["Test"].round(3).to_string())


if __name__ == "__main__":
    main()
