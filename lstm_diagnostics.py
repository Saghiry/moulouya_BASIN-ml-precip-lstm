"""
Post-processing of the LSTM runs (lstm_streamflow.py):
  1. multi-seed summary: mean and standard deviation of the test scores per configuration;
  2. hydrograph and flow-duration curve, observed vs simulated, on the test period;
  3. station-level test metrics for S1 (pooled S1 scores mix stations whose
     discharges differ by orders of magnitude).

Usage:
    python lstm_diagnostics.py --results_dir results_lstm --configs S2.1 S2.2 --outdir results_diagnostics
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from common import calc_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--results_dir", default="results_lstm")
ap.add_argument("--configs", nargs="+", default=["S2.1", "S2.2"])
ap.add_argument("--outdir", default="results_diagnostics")
a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)

scores, preds = [], []
for f in sorted(glob.glob(os.path.join(a.results_dir, "lstm_*_seed*.xlsx"))):
    scores.append(pd.read_excel(f, sheet_name="Split_scores"))
    preds.append(pd.read_excel(f, sheet_name="Predictions"))
scores, preds = pd.concat(scores), pd.concat(preds)

# 1. multi-seed summary
test = scores[scores.Subset == "test"]
summ = test.groupby("Config")[["CC", "KGE", "alpha", "beta", "REL_BIAS", "NRMSE"]].agg(["mean", "std", "count"])
summ.to_excel(os.path.join(a.outdir, "multiseed_test_summary.xlsx"))
print(summ.round(3).to_string())

# 2. hydrograph and flow-duration curve on the test period (target Station 19)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
tp = preds[(preds.Subset == "test") & preds.Config.isin(a.configs)].copy()
tp["Date"] = pd.to_datetime(tp["Date"])
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
obs = tp.groupby("Date")["Q_obs"].first()
ax1.plot(obs.index, obs.values, color="black", lw=1, label="Observed")
for c in a.configs:
    s = tp[tp.Config == c].groupby("Date")["Q_sim"]
    m = s.mean(); ax1.plot(m.index, m.values, lw=1, label=f"{c} (mean of seeds)")
    if s.count().max() > 1:
        ax1.fill_between(m.index, s.min().values, s.max().values, alpha=0.2)
ax1.set_ylabel("Q (m³ s⁻¹)"); ax1.set_title("Test period – daily discharge at Station 19"); ax1.legend()
def fdc(v):
    v = np.sort(np.asarray(v))[::-1]; return 100 * np.arange(1, len(v) + 1) / (len(v) + 1), v
x, v = fdc(obs.values); ax2.plot(x, v, color="black", lw=1.5, label="Observed")
for c in a.configs:
    x, v = fdc(tp[tp.Config == c].groupby("Date")["Q_sim"].mean().values); ax2.plot(x, v, lw=1.2, label=c)
ax2.set_yscale("symlog", linthresh=1); ax2.set_xlabel("Exceedance probability (%)"); ax2.set_ylabel("Q (m³ s⁻¹)")
ax2.set_title("Flow-duration curves – test period"); ax2.legend(); ax2.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "hydrograph_fdc_test.png"), dpi=600)

# 3. station-level test metrics for S1
s1 = preds[(preds.Config == "S1") & (preds.Subset == "test")]
if len(s1):
    st = pd.DataFrame([{"Station": sid, "Seed": sd, **calc_metrics(g.Q_obs, g.Q_sim)}
                       for (sid, sd), g in s1.groupby(["ID", "Seed"])])
    st.to_excel(os.path.join(a.outdir, "S1_station_test_metrics.xlsx"), index=False)
    print(st.groupby("Station")[["KGE", "CC", "REL_BIAS"]].mean().round(2).to_string())
