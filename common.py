"""
Shared utilities: evaluation metrics and calendar features.

Metric definitions follow Section 2.7 of the manuscript:
  CC        Pearson correlation
  RMSE      root-mean-square error (mm per time step for precipitation)
  NRMSE     RMSE / mean(observed)
  REL_BIAS  100 * (mean(sim) - mean(obs)) / mean(obs)
  KGE       1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)   (Gupta et al., 2009)
            alpha = std(sim)/std(obs), beta = mean(sim)/mean(obs)
"""
import numpy as np
import pandas as pd

EPS = 1e-6


def calc_metrics(y_true, y_pred):
    """Return CC, R2, NSE, RMSE, BIAS, REL_BIAS, MAE, NRMSE, KGE, alpha, beta."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    keys = ["N", "CC", "R2", "NSE", "RMSE", "BIAS", "REL_BIAS", "MAE", "NRMSE", "KGE", "alpha", "beta"]
    if mask.sum() < 2:
        return {k: np.nan for k in keys}
    yt, yp = y_true[mask], y_pred[mask]
    cc = np.corrcoef(yt, yp)[0, 1]
    rmse = np.sqrt(np.mean((yt - yp) ** 2))
    sst = np.sum((yt - yt.mean()) ** 2)
    nse = 1 - np.sum((yt - yp) ** 2) / (sst + EPS)
    alpha = (np.std(yp) + EPS) / (np.std(yt) + EPS)
    beta = (np.mean(yp) + EPS) / (np.mean(yt) + EPS)
    kge = 1 - np.sqrt((cc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    return dict(N=int(mask.sum()), CC=cc, R2=nse, NSE=nse, RMSE=rmse,
                BIAS=np.mean(yp - yt),
                REL_BIAS=100 * np.sum(yp - yt) / (np.sum(yt) + EPS),
                MAE=np.mean(np.abs(yt - yp)),
                NRMSE=rmse / (np.mean(yt) + EPS),
                KGE=kge, alpha=alpha, beta=beta)


# ----------------------------------------------------------------------
# Calendar features of the bias-correction models (Section 2.4.1)
# ----------------------------------------------------------------------
SEASON_DAY = {"DJF": 15, "MAM": 105, "JJA": 195, "SON": 285}   # representative day of each season


def add_daily_features(df):
    d = pd.to_datetime(df["Date"])
    doy = d.dt.dayofyear
    df["DOY_sin"] = np.sin(2 * np.pi * doy / 365)
    df["DOY_cos"] = np.cos(2 * np.pi * doy / 365)
    return df, ["DOY_sin", "DOY_cos"]


def add_monthly_features(df):
    s = df["Date"].astype(str).str.strip()
    d = pd.to_datetime(s, format="%m/%Y", errors="coerce")           # e.g. "06/2000"
    d = d.fillna(pd.to_datetime(s, errors="coerce"))                # e.g. "2000-06-01"
    df["Date"] = d
    month = d.dt.month
    df["Month_sin"] = np.sin(2 * np.pi * month / 12)
    df["Month_cos"] = np.cos(2 * np.pi * month / 12)
    return df, ["Month_sin", "Month_cos"]


def add_seasonal_features(df):
    """Seasons coded 'DJF-2001', 'MAM-2001', ... (DJF-2001 = Dec 2000 to Feb 2001)."""
    s = df["Date"].astype(str).str.strip()
    season = s.str.split("-").str[0]
    df["Season"] = season
    day = season.map(SEASON_DAY)
    df["Day_sin"] = np.sin(2 * np.pi * day / 365)
    df["Day_cos"] = np.cos(2 * np.pi * day / 365)
    dummies = pd.get_dummies(season, prefix="S").astype(float)
    for c in ["S_DJF", "S_JJA", "S_MAM", "S_SON"]:          # fixed order and complete set
        df[c] = dummies[c] if c in dummies else 0.0
    return df, ["Day_sin", "Day_cos"], ["S_DJF", "S_JJA", "S_MAM", "S_SON"]
