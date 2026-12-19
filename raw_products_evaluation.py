"""
Station-level evaluation of the uncorrected products against the gauges
(Figure 3 of the manuscript; Sections 2.2 and 3.1.1).

For each of the 27 gauges, the grid values of ERA5-Land, CHIRPS and GPM
IMERG-F at the gauge location are compared with the gauge record over
June 2000 - December 2023:
  - daily: all days with a gauge value;
  - monthly: sums over calendar months; a month is used only if the gauge
    has no missing day in it;
  - seasonal: sums over DJF, MAM, JJA, SON (DJF assigned to the year of
    January-February); a season is used only if its three months are complete.
Metrics (CC, REL_BIAS, RMSE, KGE, alpha, beta) are computed station by station.

GPM_SCALE: in the input files used in the study, the GPM column was
extracted with a unit error (values twice too large); GPM values are therefore
multiplied by GPM_SCALE = 0.5 before evaluation. The tree-based correction
models are insensitive to such a constant factor. Set GPM_SCALE = 1 for
correctly extracted data.

Usage:
    python raw_products_evaluation.py --input_dir <folder of station files> --outdir results_raw
"""
import argparse, glob, os, re
import numpy as np
import pandas as pd

GPM_SCALE = 0.5
PRODUCTS = {"ERA5": "P ERA5", "CHIRPS": "P CHIRPS", "GPM": "P GPM"}
START, END = pd.Timestamp("2000-06-01"), pd.Timestamp("2023-12-31")


def metrics(s, o):
    m = s.notna() & o.notna(); s, o = s[m].astype(float), o[m].astype(float)
    if len(o) < 3 or o.std() == 0:
        return dict(N=len(o), CC=np.nan, REL_BIAS=np.nan, RMSE=np.nan, KGE=np.nan, alpha=np.nan, beta=np.nan)
    r = np.corrcoef(s, o)[0, 1]; a = s.std() / o.std(); b = s.mean() / o.mean()
    return dict(N=len(o), CC=r, REL_BIAS=100 * (s.mean() - o.mean()) / o.mean(),
                RMSE=np.sqrt(((s - o) ** 2).mean()), KGE=1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2),
                alpha=a, beta=b)


def evaluate(path):
    st = re.sub(r"_GLOBAL_Daily_merged_tous_les_pas\.xlsx$", "", os.path.basename(path))
    x = pd.ExcelFile(path)
    d = x.parse(x.sheet_names[0]); d["Date"] = pd.to_datetime(d["Date"])
    d = d[(d.Date >= START) & (d.Date <= END)].set_index("Date")[list(PRODUCTS.values()) + ["P Station"]].copy()
    d["P GPM"] = d["P GPM"] * GPM_SCALE
    out = []
    for p, c in PRODUCTS.items():
        out.append(dict(Station=st, Scale="Daily", Product=p, **metrics(d[c], d["P Station"])))
    g = d.groupby(d.index.to_period("M"))
    complete = (g["P Station"].count() == g.size()) & (g.size() == g.size().index.days_in_month)
    mon = g.sum(min_count=1)[complete]
    for p, c in PRODUCTS.items():
        out.append(dict(Station=st, Scale="Monthly", Product=p, **metrics(mon[c], mon["P Station"])))
    idx = mon.index
    season = np.select([idx.month.isin([12, 1, 2]), idx.month.isin([3, 4, 5]), idx.month.isin([6, 7, 8])],
                       ["DJF", "MAM", "JJA"], "SON")
    year = np.where(idx.month == 12, idx.year + 1, idx.year)
    gs = mon.groupby([season, year]); sea = gs.sum()[gs.size() == 3]
    for p, c in PRODUCTS.items():
        out.append(dict(Station=st, Scale="Seasonal", Product=p, **metrics(sea[c], sea["P Station"])))
    return out


def figure(res, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    P = ["ERA5", "CHIRPS", "GPM"]; COL = {"ERA5": "#7B6BB5", "CHIRPS": "#C9A227", "GPM": "#C0504D"}
    LAB = {"ERA5": "ERA5-Land (raw)", "CHIRPS": "CHIRPS (raw)", "GPM": "GPM IMERG-F (raw)"}
    S = ["Daily", "Monthly", "Seasonal"]; M = ["CC", "REL_BIAS", "RMSE", "KGE"]
    YL = {"CC": "CC (–)", "REL_BIAS": "REL_BIAS (%)", "RMSE": "RMSE (mm)", "KGE": "KGE (–)"}
    UNIT = {"Daily": "mm day$^{-1}$", "Monthly": "mm month$^{-1}$", "Seasonal": "mm season$^{-1}$"}
    fig, ax = plt.subplots(4, 3, figsize=(10, 12.5))
    for i, m in enumerate(M):
        allv = res[res.Scale.isin(S)][m].dropna(); lo, hi = allv.min(), allv.max()
        for j, s in enumerate(S):
            a = ax[i, j]; data = [res[(res.Scale == s) & (res.Product == p)][m].dropna().values for p in P]
            bp = a.boxplot(data, positions=[1, 2, 3], widths=0.6, patch_artist=True, whis=1.5,
                           medianprops=dict(color="black", lw=2),
                           flierprops=dict(marker="o", mfc="white", mec="black", ms=6))
            for b, p in zip(bp["boxes"], P): b.set_facecolor(COL[p])
            a.set_xticks([]); a.grid(axis="y", ls="--", color="0.75", lw=0.8); a.set_axisbelow(True)
            if m in ("REL_BIAS", "KGE"): a.axhline(0, color="0.4", lw=1)
            if m == "RMSE":
                a.set_ylim(0, None); a.text(0.03, 0.95, UNIT[s], transform=a.transAxes, va="top", style="italic")
            else:
                pad = 0.05 * (hi - lo); a.set_ylim(lo - pad, hi + pad)
                if j > 0: a.set_yticklabels([])
            if j == 0: a.set_ylabel(YL[m], fontweight="bold")
            if i == 0: a.set_title(s, fontweight="bold")
        ax[i, 0].text(-0.32, 1.04, f"({'abcd'[i]})", transform=ax[i, 0].transAxes, fontweight="bold", fontsize=12)
    for j in range(3): ax[0, j].set_ylim(ax[0, 0].get_ylim()[0], 1.0)
    fig.legend(handles=[Patch(facecolor=COL[p], edgecolor="black", label=LAB[p]) for p in P],
               loc="lower center", ncol=3, frameon=False, fontsize=11)
    fig.tight_layout(rect=[0, 0.035, 1, 1]); fig.savefig(path, dpi=600)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True); ap.add_argument("--outdir", default="results_raw")
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    files = sorted(f for f in glob.glob(os.path.join(a.input_dir, "*.xlsx")) if not os.path.basename(f).startswith("~$"))
    res = pd.DataFrame([r for f in files for r in evaluate(f)])
    with pd.ExcelWriter(os.path.join(a.outdir, "raw_products_station_metrics.xlsx")) as w:
        for s in ["Daily", "Monthly", "Seasonal"]:
            res[res.Scale == s].to_excel(w, sheet_name=s, index=False)
        res.groupby(["Scale", "Product"]).median(numeric_only=True).reset_index().to_excel(w, sheet_name="Medians", index=False)
    figure(res, os.path.join(a.outdir, "Figure3_raw_products.png"))
    print(res.groupby(["Scale", "Product"])[["CC", "REL_BIAS", "RMSE", "KGE"]].median().round(2))
