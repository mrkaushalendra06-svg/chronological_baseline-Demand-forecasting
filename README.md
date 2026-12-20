# TASK02chronological_baseline/Demand-forecasting.
readme_text = """# ML Engineer Internship — Task 02: Build Chronological Baseline

## Overview
Evaluates strictly causal **Last-Value** and **Moving-Average (3-day and 7-day)** baselines on a chronological holdout using `practice-data-2.csv` (synthetic practice dataset; no real client data or credentials).

## Workflow & Causality
1. Load `practice-data-2.csv` (`date`, `sku` as text, `units`, `promotion` per `data-dictionary-2.csv`).
2. Validate non-empty input, required columns, non-negative `units`, and binary `promotion` (`0` or `1`).
3. Sort chronologically per SKU (`["sku", "date"]`) and shift prior `units` by `1` (`groupby("sku")["units"].shift(1)`) so forecasts only use past observations—never future values.
4. Hold out the final `14` observations per SKU (`42` holdout rows total across `SKU-01`, `SKU-02`, and `SKU-03`) and compute MAE, RMSE, and MAPE.

## Setup & Reproduction
```bash
first you have to install python extension *python -m install pip --upgrade pip setuptools wheels*
then, first you have to python -m install pip --upgrade pip setuptools wheels
create baseline_comparision.py
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute baseline_comparison.ipynb --inplace 
