"""
LSTM streamflow simulation (Sections 2.5 and 2.6).

Configurations (input workbook columns as in the study):
  S1   : each station's own rainfall predicts its own discharge (20 stations, stacked, column ID)
  S2.1 : Q19 from the rainfall of 16 upstream gauges
  S2.2 : S2.1 + rainfall of Stations 11 and 12 reconstructed with LightGBM
  S3.1 : S2.2 + discharge of 15 upstream stations
  S3.2 : S3.1 + discharge of Station 12
The target is always column 'Q'. The discharge of the target station (Q19) is
never an input.

Method
 - Records with any missing input or target value are removed.
 - 30-day input windows, built per station and never spanning a data gap,
   predict discharge on the following day.
 - Chronological split on the calendar between the first and last usable
   dates: first 70 % training, next 15 % validation (early stopping), last 15 % test.
 - Inputs are z-score standardised with training-period statistics only.
 - Network: LSTM(64) - Dropout(0.2) - LSTM(32) - Dropout(0.2) - Dense(16, ReLU) - Dense(1);
   Adam, MSE loss, batch 32, up to 100 epochs, early stopping (patience 10).
 - Blocked 10-fold cross-validation on the first 85 %: contiguous calendar
   blocks applied to all stations; training windows whose target lies within
   30 days of the validation block are removed; a 30-day buffer separates the
   cross-validation period from the test period; each fold is trained for the
   number of epochs selected by early stopping in the main run.
 - Several random seeds can be run (--seeds 1 2 3 ...).

Usage:
    python lstm_streamflow.py --config S2.1 --data Base_S2.1.xlsx --seeds 42
"""
import argparse, os, random
import numpy as np
import pandas as pd
from common import calc_metrics

SEQ_LEN, BUFFER, N_FOLDS = 30, 30, 10
STATIC_MET = ["Z", "Longitude W", "Latitude N", "Tmin", "Tmax", "u", "v", "pressure"]
CAL = ["DOY_sin", "DOY_cos"]
P_S21 = ["P1", "P2", "P4", "P8", "P9", "P15", "P16", "P17", "P19", "P20", "P22", "P23", "P24", "P25", "P26", "P28"]
P_S22 = P_S21 + ["P11", "P12"]
Q_S31 = ["Q1", "Q2", "Q4", "Q8", "Q9", "Q15", "Q16", "Q17", "Q20", "Q22", "Q23", "Q24", "Q25", "Q26", "Q28"]
CONFIGS = {
    "S1":   STATIC_MET + ["P Station", "P-1", "P-2", "P-3", "P-4"] + CAL,
    "S2.1": STATIC_MET + P_S21 + CAL,
    "S2.2": STATIC_MET + P_S22 + CAL,
    "S3.1": STATIC_MET + P_S22 + Q_S31 + CAL,
    "S3.2": STATIC_MET + P_S22 + Q_S31 + ["Q12"] + CAL,
}
TARGET = "Q"


def set_seed(seed):
    import tensorflow as tf
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)


def build_model(n_features):
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    m = Sequential([Input((SEQ_LEN, n_features)),
                    LSTM(64, return_sequences=True), Dropout(0.2),
                    LSTM(32), Dropout(0.2),
                    Dense(16, activation="relu"), Dense(1)])
    m.compile(optimizer="adam", loss="mse")
    return m


def load(path, features):
    df = pd.read_excel(path)
    df["Date"] = pd.to_datetime(df["Date"])
    doy = df["Date"].dt.dayofyear
    df["DOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["DOY_cos"] = np.cos(2 * np.pi * doy / 365.25)
    if "ID" not in df:
        df["ID"] = 19
    missing = [c for c in features + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    assert "Q19" not in features
    for c in features + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=features + [TARGET, "ID", "Date"]).sort_values(["ID", "Date"]).reset_index(drop=True)


def make_sequences(df, features):
    """30-day windows per station, never spanning a gap; target = next day."""
    X, y, dates, ids = [], [], [], []
    for sid, g in df.groupby("ID"):
        seg = (g["Date"].diff().dt.days != 1).cumsum()
        for _, s in g.groupby(seg):
            if len(s) <= SEQ_LEN:
                continue
            f, t, d = s[features].values, s[TARGET].values, s["Date"].values
            for i in range(len(s) - SEQ_LEN):
                X.append(f[i:i + SEQ_LEN]); y.append(t[i + SEQ_LEN])
                dates.append(d[i + SEQ_LEN]); ids.append(sid)
    return np.array(X, float), np.array(y, float), pd.to_datetime(np.array(dates)), np.array(ids)


def standardise(X_fit, *arrays):
    mu = X_fit.reshape(-1, X_fit.shape[2]).mean(0)
    sd = X_fit.reshape(-1, X_fit.shape[2]).std(0)
    sd[sd == 0] = 1.0                                  # constant inputs (e.g. static descriptors in S2/S3)
    return [(a - mu) / sd for a in (X_fit,) + arrays]


def run(config, data, seed, outdir, do_cv=True, max_epochs=100):
    from tensorflow.keras.callbacks import EarlyStopping
    feats = CONFIGS[config]
    df = load(data, feats)
    X, y, dates, ids = make_sequences(df, feats)

    # chronological split on the calendar between first and last usable dates
    cal = pd.date_range(df["Date"].min(), df["Date"].max())
    d70, d85 = cal[int(np.floor(0.70 * len(cal)))], cal[int(np.floor(0.85 * len(cal)))]
    tr, va, te = dates < d70, (dates >= d70) & (dates < d85), dates >= d85
    print(f"[{config} seed {seed}] N = {len(y)} (train {tr.sum()}, val {va.sum()}, test {te.sum()}); "
          f"test {dates[te].min().date()} - {dates[te].max().date()}")

    set_seed(seed)
    Xtr, Xva, Xte, Xall = standardise(X[tr], X[va], X[te], X)
    model = build_model(X.shape[2])
    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    h = model.fit(Xtr, y[tr], validation_data=(Xva, y[va]), epochs=max_epochs,
                  batch_size=32, callbacks=[es], verbose=0)
    best_epoch = int(np.argmin(h.history["val_loss"]) + 1)
    sim = model.predict(Xall, verbose=0).ravel()
    subset = np.where(tr, "train", np.where(va, "validation", "test"))
    pred = pd.DataFrame({"Date": dates, "ID": ids, "Q_obs": y, "Q_sim": sim, "Subset": subset,
                         "Config": config, "Seed": seed})
    split_scores = pd.DataFrame([{"Config": config, "Seed": seed, "Subset": s,
                                  **calc_metrics(y[subset == s], sim[subset == s])}
                                 for s in ["train", "validation", "test"]])

    cv_scores = pd.DataFrame()
    if do_cv:   # blocked 10-fold CV on the first 85 %, with 30-day buffers
        cv_end = d85 - pd.Timedelta(days=BUFFER)
        cv_days = pd.date_range(cal[0], cv_end - pd.Timedelta(days=1))
        blocks = np.array_split(cv_days, N_FOLDS)
        rows = []
        for k, b in enumerate(blocks, 1):
            vmask = (dates >= b[0]) & (dates <= b[-1])
            tmask = (dates < cv_end) & ~vmask & ~((dates >= b[0] - pd.Timedelta(days=BUFFER)) &
                                                 (dates <= b[-1] + pd.Timedelta(days=BUFFER)))
            set_seed(seed)
            Xt, Xv = standardise(X[tmask], X[vmask])
            m = build_model(X.shape[2])
            m.fit(Xt, y[tmask], epochs=best_epoch, batch_size=32, verbose=0)
            rows.append({"Config": config, "Seed": seed, "Fold": k, "Set": "train",
                         **calc_metrics(y[tmask], m.predict(Xt, verbose=0).ravel())})
            rows.append({"Config": config, "Seed": seed, "Fold": k, "Set": "validation",
                         **calc_metrics(y[vmask], m.predict(Xv, verbose=0).ravel())})
        cv_scores = pd.DataFrame(rows)

    os.makedirs(outdir, exist_ok=True)
    tag = f"{config}_seed{seed}"
    with pd.ExcelWriter(os.path.join(outdir, f"lstm_{tag}.xlsx")) as w:
        pd.DataFrame({"item": ["N", "train", "validation", "test", "test_start", "test_end", "best_epoch", "features"],
                      "value": [len(y), tr.sum(), va.sum(), te.sum(), dates[te].min().date(),
                                dates[te].max().date(), best_epoch, ", ".join(feats)]}) \
          .to_excel(w, sheet_name="Info", index=False)
        split_scores.to_excel(w, sheet_name="Split_scores", index=False)
        if len(cv_scores):
            cv_scores.to_excel(w, sheet_name="BlockedCV_folds", index=False)
            cv_scores.drop(columns="Fold").groupby(["Config", "Seed", "Set"]).mean(numeric_only=True) \
                     .reset_index().to_excel(w, sheet_name="BlockedCV_mean", index=False)
        pred.to_excel(w, sheet_name="Predictions", index=False)
    print(split_scores[["Subset", "CC", "KGE", "REL_BIAS", "NRMSE"]].round(3).to_string(index=False))
    return split_scores, cv_scores, pred


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--data", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--no_cv", action="store_true")
    ap.add_argument("--outdir", default="results_lstm")
    ap.add_argument("--max_epochs", type=int, default=100)
    a = ap.parse_args()
    for s in a.seeds:
        run(a.config, a.data, s, a.outdir, do_cv=not a.no_cv, max_epochs=a.max_epochs)
