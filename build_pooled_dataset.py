"""
Build the pooled input workbook of the bias-correction models from the
per-station workbooks (one Excel file per station, with a daily sheet and the
sheets 'Mensuel' and 'Saisonnier').

Output: one Excel file with the sheets 'Journalier', 'Mensuel' and 'Saisonnier',
in which the rows of all stations are stacked (column 'ID' identifies the station).

Usage:
    python build_pooled_dataset.py --input_dir <folder of station files> --output pooled.xlsx
"""
import argparse, glob, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--input_dir", required=True)
ap.add_argument("--output", default="pooled_correction_dataset.xlsx")
a = ap.parse_args()

files = sorted(f for f in glob.glob(os.path.join(a.input_dir, "*.xlsx"))
               if not os.path.basename(f).startswith("~$"))
sheets = {"Journalier": [], "Mensuel": [], "Saisonnier": []}
for f in files:
    x = pd.ExcelFile(f)
    daily = next((s for s in x.sheet_names if s.lower().startswith(("journ", "donn", "daily"))), x.sheet_names[0])
    sheets["Journalier"].append(x.parse(daily))
    sheets["Mensuel"].append(x.parse("Mensuel"))
    sheets["Saisonnier"].append(x.parse("Saisonnier"))
with pd.ExcelWriter(a.output) as w:
    for name, parts in sheets.items():
        pd.concat(parts, ignore_index=True).to_excel(w, sheet_name=name, index=False)
print(f"{len(files)} stations pooled into {a.output}")
