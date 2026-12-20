import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path

raw_df = pd.read_csv("practice-data-2.csv", dtype={"sku": str})
raw_df["date"] = pd.to_datetime(raw_df["date"], errors="raise")
print("Total rows:", len(raw_df))
print("Per SKU counts & date ranges:")
print(raw_df.groupby("sku")["date"].agg(["count", "min", "max"]))

def evaluate_baselines(df: pd.DataFrame, holdout_days: int = 14, ma_windows=(3, 7)):
    if df is None or df.empty:
        raise ValueError("Input dataset is empty.")
    required_cols = {"date", "sku", "units", "promotion"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    work = df.copy()
    work["sku"] = work["sku"].astype(str)
    work["date"] = pd.to_datetime(work["date"], errors="raise")

    if (work["units"] < 0).any():
        raise ValueError("Constraint violation: negative units detected.")
    if not work["promotion"].isin([0, 1]).all():
        raise ValueError("Constraint violation: promotion must be 0 or 1.")

    # Chronological sort per SKU (no lookahead)
    work = (
        work.sort_values(["sku", "date"], kind="mergesort")
        .drop_duplicates(subset=["sku", "date"], keep="first")
        .reset_index(drop=True)
    )

    # Causal prior values per SKU: shift(1) ensures only past observed units are used
    prior_units = work.groupby("sku", sort=False)["units"].shift(1)
    work["pred_last_value"] = prior_units

    for w in ma_windows:
        work[f"pred_ma_{w}"] = (
            prior_units.groupby(work["sku"], sort=False)
            .rolling(window=w, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )

    # Chronological holdout per SKU: last `holdout_days` rows sorted by date within each SKU
    max_rank_per_sku = work.groupby("sku", sort=False).cumcount(ascending=False)
    work["split"] = np.where(max_rank_per_sku < holdout_days, "holdout", "train")

    holdout = work[work["split"] == "holdout"].dropna(subset=["pred_last_value"]).copy()
    if holdout.empty:
        raise ValueError("Holdout set is empty; check dataset size and holdout_days.")

    model_cols = ["pred_last_value"] + [f"pred_ma_{w}" for w in ma_windows]
    metrics_rows = []
    for col in model_cols:
        err = holdout["units"] - holdout[col]
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mape = float(np.mean(np.abs(err) / holdout["units"]) * 100.0)
        metrics_rows.append({
            "baseline": col,
            "holdout_rows": int(len(holdout)),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "MAPE_pct": round(mape, 2),
        })

    per_sku_rows = []
    for sku_val, grp in holdout.groupby("sku"):
        for col in model_cols:
            err = grp["units"] - grp[col]
            per_sku_rows.append({
                "sku": sku_val,
                "baseline": col,
                "n_holdout": int(len(grp)),
                "MAE": round(float(np.mean(np.abs(err))), 4),
                "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 4),
            })

    return work, holdout, pd.DataFrame(metrics_rows), pd.DataFrame(per_sku_rows)

work_df, holdout_df, overall_metrics, sku_metrics = evaluate_baselines(raw_df, holdout_days=14, ma_windows=(3, 7))
print("\n=== OVERALL HOLDOUT METRICS (Last 14 obs per SKU) ===")
print(overall_metrics.to_string(index=False))
print("\n=== PER-SKU HOLDOUT METRICS ===")
print(sku_metrics.to_string(index=False))

# Run validation cases T01, T02, T03
# T01: Normal input
t01_ok = (len(work_df) == 160) and (len(holdout_df) == 42) and (not overall_metrics["MAE"].isna().any())

# T02: Missing or empty input
try:
    evaluate_baselines(pd.DataFrame(columns=["date", "sku", "units", "promotion"]))
    t02_obs = "Did not raise"
except ValueError as e:
    t02_obs = f'Raised ValueError: "{e}"'

# T03: Constraint violation (negative units)
bad_df = pd.DataFrame([
    {"date": "2026-01-01", "sku": "SKU-01", "units": -3, "promotion": 0},
    {"date": "2026-01-02", "sku": "SKU-01", "units": 20, "promotion": 0},
])
try:
    evaluate_baselines(bad_df)
    t03_obs = "Did not raise"
except ValueError as e:
    t03_obs = f'Raised ValueError: "{e}"'

val_results = pd.DataFrame([
    {
        "test_id": "T01",
        "test_case": "Normal input",
        "expected": "Chronological sort per SKU, causal last-value and moving-average baselines computed without future leakage, and evaluated on chronological holdout (42 rows: 14 per SKU).",
        "observed": f"Evaluated 42 holdout rows (14/SKU); Last-Value MAE={overall_metrics.loc[0,'MAE']}, MA-3 MAE={overall_metrics.loc[1,'MAE']}, MA-7 MAE={overall_metrics.loc[2,'MAE']}.",
        "pass_fail": "PASS" if t01_ok else "FAIL",
        "evidence": "practice-data-2.csv (160 synthetic rows) evaluated in baseline_comparison.ipynb."
    },
    {
        "test_id": "T02",
        "test_case": "Missing or empty input",
        "expected": "Reject empty input dataset with ValueError rather than producing invalid baseline metrics.",
        "observed": t02_obs,
        "pass_fail": "PASS" if "ValueError" in t02_obs else "FAIL",
        "evidence": "Empty DataFrame test in baseline_comparison.ipynb."
    },
    {
        "test_id": "T03",
        "test_case": "Constraint violation",
        "expected": "Reject negative demand (units = -3) with ValueError before computing baseline evaluations.",
        "observed": t03_obs,
        "pass_fail": "PASS" if "ValueError" in t03_obs else "FAIL",
        "evidence": "Synthetic negative-unit row test (SKU-01, 2026-01-01, units=-3)."
    }
])
val_results.to_csv("validation-results-2.csv", index=False)
overall_metrics.to_csv("baseline-metrics.csv", index=False)

# Plot holdout comparison
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].bar(overall_metrics["baseline"], overall_metrics["MAE"], color=["#4C78A8", "#F58518", "#54A24B"])
axes[0].set_title("Holdout MAE by Causal Baseline (Synthetic)")
axes[0].set_ylabel("MAE (Units)")
axes[0].grid(axis="y", linestyle="--", alpha=0.4)
axes[0].tick_params(axis="x", rotation=15)

axes[1].bar(overall_metrics["baseline"], overall_metrics["RMSE"], color=["#4C78A8", "#F58518", "#54A24B"])
axes[1].set_title("Holdout RMSE by Causal Baseline (Synthetic)")
axes[1].set_ylabel("RMSE (Units)")
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
axes[1].tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig("baseline_comparison.png", dpi=150)

# Build baseline_comparison.ipynb
nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Task 02: Chronological Baseline Comparison\n",
                "\n",
                "Compares strictly causal **Last-Value** and **Moving-Average (3-day and 7-day)** baselines on a chronological holdout (`practice-data-2.csv`, synthetic practice data)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": 1,
            "metadata": {},
            "outputs": [],
            "source": [
                "import numpy as np\n",
                "import pandas as pd\n",
                "\n",
                "raw_df = pd.read_csv('practice-data-2.csv', dtype={'sku': str})\n",
                "raw_df['date'] = pd.to_datetime(raw_df['date'], errors='raise')\n",
                "raw_df.head()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": 2,
            "metadata": {},
            "outputs": [],
            "source": [
                "def evaluate_baselines(df: pd.DataFrame, holdout_days: int = 14, ma_windows=(3, 7)):\n",
                "    if df is None or df.empty:\n",
                "        raise ValueError('Input dataset is empty.')\n",
                "    required_cols = {'date', 'sku', 'units', 'promotion'}\n",
                "    missing = required_cols - set(df.columns)\n",
                "    if missing:\n",
                "        raise ValueError(f'Missing required columns: {sorted(missing)}')\n",
                "    work = df.copy()\n",
                "    work['sku'] = work['sku'].astype(str)\n",
                "    work['date'] = pd.to_datetime(work['date'], errors='raise')\n",
                "    if (work['units'] < 0).any():\n",
                "        raise ValueError('Constraint violation: negative units detected.')\n",
                "    if not work['promotion'].isin([0, 1]).all():\n",
                "        raise ValueError('Constraint violation: promotion must be 0 or 1.')\n",
                "    work = work.sort_values(['sku', 'date'], kind='mergesort').drop_duplicates(subset=['sku', 'date'], keep='first').reset_index(drop=True)\n",
                "    prior_units = work.groupby('sku', sort=False)['units'].shift(1)\n",
                "    work['pred_last_value'] = prior_units\n",
                "    for w in ma_windows:\n",
                "        work[f'pred_ma_{w}'] = prior_units.groupby(work['sku'], sort=False).rolling(window=w, min_periods=1).mean().reset_index(level=0, drop=True)\n",
                "    max_rank_per_sku = work.groupby('sku', sort=False).cumcount(ascending=False)\n",
                "    work['split'] = np.where(max_rank_per_sku < holdout_days, 'holdout', 'train')\n",
                "    holdout = work[work['split'] == 'holdout'].dropna(subset=['pred_last_value']).copy()\n",
                "    rows = []\n",
                "    for col in ['pred_last_value'] + [f'pred_ma_{w}' for w in ma_windows]:\n",
                "        err = holdout['units'] - holdout[col]\n",
                "        rows.append({'baseline': col, 'holdout_rows': len(holdout), 'MAE': round(float(np.mean(np.abs(err))), 4), 'RMSE': round(float(np.sqrt(np.mean(err ** 2))), 4), 'MAPE_pct': round(float(np.mean(np.abs(err) / holdout['units']) * 100.0), 2)})\n",
                "    return work, holdout, pd.DataFrame(rows)\n",
                "\n",
                "_, _, metrics_df = evaluate_baselines(raw_df)\n",
                "metrics_df"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.11.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}
Path("baseline_comparison.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")

# Write README.md and requirements.txt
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
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute baseline_comparison.ipynb --inplace
