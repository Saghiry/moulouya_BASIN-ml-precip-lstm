# Sequential ML–DL framework for multi-source precipitation correction and streamflow simulation (Moulouya Basin)

Code accompanying the manuscript *“A Sequential Machine Learning and Deep Learning Framework for
Multi-Source Precipitation Correction and Streamflow Prediction in the Data-Scarce Semi-Arid
Moulouya Basin, Eastern Morocco”*.

The scripts implement the workflow described in Sections 2.2–2.7 of the manuscript. They were
consolidated from the authors' original Colab notebooks; because of random partitions, library
versions and hardware, re-running them may give scores that differ slightly from the published values.

## Data
Rain-gauge and discharge data were provided by the Moulouya Hydraulic Basin Agency (ABHM) and cannot
be redistributed; access can be requested from the ABHM. Gridded products (GPM IMERG Final V06,
ERA5-Land, CHIRPS v2.0) are publicly available. The expected input formats are described at the top
of each script.

## Workflow

| Step | Script | Manuscript |
|---|---|---|
| 1. Evaluation of the uncorrected products at the gauges | `raw_products_evaluation.py` | Sections 2.2, 3.1.1; Figure 3 |
| 2. Pooled input of the correction models | `build_pooled_dataset.py` | Section 2.4.1 |
| 3. Bias correction (ET, CatBoost, LightGBM × daily, monthly, seasonal): 70/15/15 split, 10-fold CV on 85 %, test, LOSO, feature importance, final model | `bias_correction.py` | Sections 2.4, 3.1; Tables 4, 6, 7; Figures 4, 5 |
| 4. Reconstruction of daily rainfall at Stations 11 and 12 with the final LightGBM daily model | `reconstruct_rainfall.py` | Sections 2.1, 2.5 |
| 5. LSTM streamflow simulation (S1, S2.1, S2.2, S3.1, S3.2): chronological 70/15/15 split, blocked 10-fold CV with 30-day buffers, test, multiple seeds | `lstm_streamflow.py` | Sections 2.5, 2.6, 3.2; Tables 5, 8–11 |
| 6. Multi-seed summary, hydrograph and flow-duration curve (test period), station-level S1 metrics | `lstm_diagnostics.py` | — |

Metrics (CC, RMSE, NRMSE, REL_BIAS, KGE, α, β) are defined in `common.py` (Section 2.7).

## Example
```bash
pip install -r requirements.txt
python raw_products_evaluation.py --input_dir station_files/ --outdir results_raw
python build_pooled_dataset.py --input_dir station_files/ --output pooled.xlsx
for m in ET CB LGBM; do for s in daily monthly seasonal; do
  python bias_correction.py --data pooled.xlsx --model $m --scale $s; done; done
python reconstruct_rainfall.py --model results_correction/final_model_LGBM_daily.joblib \
       --data stations_11_12_predictors.xlsx
python lstm_streamflow.py --config S2.1 --data Base_S2.1.xlsx --seeds 1 2 3 4 5
python lstm_streamflow.py --config S2.2 --data Base_S2.2.xlsx --seeds 1 2 3 4 5
python lstm_diagnostics.py --results_dir results_lstm --configs S2.1 S2.2
```

## Implementation notes
- Hyperparameters are those of Table 4, identical at the three temporal scales. In LightGBM,
  `subsample=0.8` is set but inactive (`subsample_freq=0`); it is kept so that the fitted models
  are identical to those of the study.
- Calendar predictors: day of year (daily), month (monthly), representative day of the season plus
  four season indicators (seasonal).
- Native feature importance: mean decrease in impurity (Extra Trees), PredictionValuesChange
  (CatBoost), split count (LightGBM), normalised to 100 %.
- In the correction stage, the test model is trained on the 85 % training + validation subset; LOSO
  and the final model use all samples.
- In the LSTM stage, the split dates are computed on the calendar between the first and last usable
  dates; inputs are standardised per feature with the statistics of the training windows; the
  discharge of the target station is never an input.
- The GPM column of the station files used in the study was extracted with a unit error (factor 2);
  `raw_products_evaluation.py` applies `GPM_SCALE = 0.5`. The tree-based correction models are
  insensitive to such a constant factor.
