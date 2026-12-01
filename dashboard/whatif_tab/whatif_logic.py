"""What-If scenario simulation logic using live neural network inference.

Reads bundle data files:
- `ui_ready_bundle/data/cube9_ui.npy`
- `ui_ready_bundle/model.pt`
- `ui_ready_bundle/stats.json`
- `ui_ready_bundle/data/land_mask.npy`
- `ui_ready_bundle/data/cell_district_overlap.csv`
- `ui_ready_bundle/data/cell_taluka_overlap.csv`
- `ui_ready_bundle/data/talukas_assigned.geojson`
Provides `run_whatif_scenario()` and `format_sentence()`.
Called by `whatif_view.py`.
"""

# ---- Imports ----
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.common.data_loader import (
    get_model,
    load_cell_district_overlap,
    load_cell_taluka_overlap,
    load_cube9_ui,
    load_land_mask,
    load_meta,
    load_talukas_geojson,
)
from dashboard.common.district_logic import build_grid_assignment
from ui_ready_bundle.model_inference import predict

# ---- Constants ----
ROOT = Path(__file__).resolve().parents[2]   # repository root
BUNDLE = ROOT / "ui_ready_bundle"

VAR_NAMES = {
    "tmax": "Yesterday's high temperature",
    "tmin": "Yesterday's low temperature",
    "rain": "Yesterday's rainfall",
}

VAR_DISPLAY = {
    "Yesterday's high temperature": "tmax",
    "Yesterday's low temperature": "tmin",
    "Yesterday's rainfall": "rain",
}

STATS_PATH = BUNDLE / "stats.json"
with STATS_PATH.open(encoding="utf-8") as f:
    STATS = json.load(f)


# ---- Cached loaders ----
@st.cache_data
def run_whatif_scenario(
    day_idx: int,
    scenario_var: str,
    amount: float,
    scope: str,
    apply_rain_scale: bool,
) -> Dict[str, Any]:
    """Run baseline and scenario predictions live using the 8 ResUNet ensemble.

    Applies perturbations in physical units to land cells only, normalizes back to z-scores,
    and runs full forward passes through all 8 models.

    Args:
        day_idx: Integer index of prediction date (0 = 2022-01-01).
        scenario_var: 'tmax', 'tmin', or 'rain'.
        amount: Shift in physical units (°C or mm).
        scope: 'Yesterday only' or 'All 7 days'.
        apply_rain_scale: Whether the 1.164 rain multiplier toggle is active.

    Returns:
        Dict with keys: cells, district_df, taluka_df, statewide_delta.
    """
    models = get_model()
    cube = load_cube9_ui()
    meta = load_meta()
    land_mask = load_land_mask()
    rain_scale = float(meta.get("rain_scale_k", 1.164)) if apply_rain_scale else None

    # 1. Extract 7-day input window
    X_orig = np.array(cube[day_idx : day_idx + 7], dtype=np.float32)  # (7, 9, 67, 91)
    X_scen = X_orig.copy()

    var_idx = {"tmax": 0, "tmin": 1, "rain": 2}[scenario_var]
    target_mean = float(STATS["target_mean"][var_idx])
    target_std = float(STATS["target_std"][var_idx])

    # 2. Determine target day slices
    day_slice = slice(-1, None) if scope == "Yesterday only" else slice(0, 7)

    # 3. Apply scenario perturbation in PHYSICAL units at land cells only
    phys = X_scen[day_slice, var_idx] * target_std + target_mean
    phys[:, land_mask] += amount
    if scenario_var == "rain":
        phys[:, land_mask] = np.clip(phys[:, land_mask], 0.0, None)

    # Convert back to normalized z-scores
    X_scen[day_slice, var_idx] = (phys - target_mean) / target_std

    # 4. Run model inference for baseline & scenario
    base_pred = predict(models, X_orig, rain_scale=rain_scale)
    scen_pred = predict(models, X_scen, rain_scale=rain_scale)

    # 5. Build per-cell data
    cells = build_grid_assignment(version="v3").copy()
    rows = cells["row"].values
    cols = cells["col"].values

    cell_data = {}
    for v in ["tmax", "tmin", "rain"]:
        b_grid = np.array(base_pred[v], dtype=float)
        s_grid = np.array(scen_pred[v], dtype=float)
        cell_data[f"base_{v}"] = b_grid[rows, cols]
        cell_data[f"scen_{v}"] = s_grid[rows, cols]
        cell_data[f"delta_{v}"] = cell_data[f"scen_{v}"] - cell_data[f"base_{v}"]

    for k, arr in cell_data.items():
        cells[k] = arr

    # 6. Compute district summaries (area-weighted)
    overlap_dist = load_cell_district_overlap()
    merged_dist = overlap_dist.merge(
        cells[["row", "col"] + list(cell_data.keys())],
        on=["row", "col"],
        how="inner",
    )

    dist_rows = []
    for d in meta["districts"]:
        d_sub = merged_dist[merged_dist["district"] == d]
        total_w = d_sub["area_fraction"].sum()
        if total_w > 0:
            d_dict = {"district": d}
            for k in cell_data.keys():
                d_dict[k] = float((d_sub[k] * d_sub["area_fraction"]).sum() / total_w)
            dist_rows.append(d_dict)
        else:
            # Fallback for Mumbai or districts with 0 direct land cell centroids
            d_dict = {"district": d}
            match = cells[cells["district"] == d]
            if not match.empty:
                for k in cell_data.keys():
                    d_dict[k] = float(match[k].mean())
            else:
                for k in cell_data.keys():
                    d_dict[k] = 0.0
            dist_rows.append(d_dict)

    district_df = pd.DataFrame(dist_rows)

    # 7. Compute taluka summaries (area-weighted)
    overlap_tal = load_cell_taluka_overlap()
    talukas_gj = load_talukas_geojson()
    merged_tal = overlap_tal.merge(
        cells[["row", "col"] + list(cell_data.keys())],
        on=["row", "col"],
        how="inner",
    )

    tal_rows = []
    for t_id, grp in merged_tal.groupby("taluka_id"):
        tot_w = grp["area_fraction"].sum()
        t_dict = {"taluka_id": int(t_id)}
        for k in cell_data.keys():
            t_dict[k] = float((grp[k] * grp["area_fraction"]).sum() / tot_w) if tot_w > 0 else 0.0
        tal_rows.append(t_dict)
    tal_summary_df = pd.DataFrame(tal_rows)

    meta_recs = []
    for f in talukas_gj["features"]:
        p = f["properties"]
        meta_recs.append({
            "taluka_id": int(p["taluka_id"]),
            "taluka": p["taluka"],
            "district": p["current_district"],
            "area_km2": float(p.get("area_km2", 0.0)),
        })
    meta_taluka_df = pd.DataFrame(meta_recs)
    taluka_df = meta_taluka_df.merge(tal_summary_df, on="taluka_id", how="left")

    # 8. Compute statewide land changes
    statewide_delta = {}
    for v in ["tmax", "tmin", "rain"]:
        diff_grid = np.array(scen_pred[v], dtype=float) - np.array(base_pred[v], dtype=float)
        statewide_delta[v] = float(diff_grid[land_mask].mean())

    return {
        "cells": cells,
        "district_df": district_df,
        "taluka_df": taluka_df,
        "statewide_delta": statewide_delta,
    }


# ---- Pure helpers ----
def format_sentence(scenario_var: str, amount: float, scope: str, statewide_delta: float) -> str:
    """Generate the user-facing explanation sentence for scenario impacts."""
    var_phrase = {
        "tmax": "yesterday's high" if scope == "Yesterday only" else "the last 7 days' high temperature",
        "tmin": "yesterday's low" if scope == "Yesterday only" else "the last 7 days' low temperature",
        "rain": "yesterday's rain" if scope == "Yesterday only" else "the last 7 days' rainfall",
    }[scenario_var]

    if scenario_var in ["tmax", "tmin"]:
        amt_str = f"{abs(amount):.0f} °C warmer" if amount > 0 else f"{abs(amount):.0f} °C cooler"
    else:
        amt_str = f"{abs(amount):.0f} mm higher" if amount > 0 else f"{abs(amount):.0f} mm lower"

    target_var_word = {
        "tmax": "high",
        "tmin": "low",
        "rain": "rainfall",
    }[scenario_var]

    if scenario_var in ["tmax", "tmin"]:
        if abs(statewide_delta) < 0.2:
            change_str = "about the same"
        elif statewide_delta > 0:
            change_str = f"about {statewide_delta:.1f} °C higher"
        else:
            change_str = f"about {abs(statewide_delta):.1f} °C lower"
    else:
        if abs(statewide_delta) < 0.5:
            change_str = "about the same"
        elif statewide_delta > 0:
            change_str = f"about {round(statewide_delta)} mm higher"
        else:
            change_str = f"about {abs(round(statewide_delta))} mm lower"

    return f"If {var_phrase} had been {amt_str}, tomorrow's {target_var_word} would be {change_str} across Maharashtra."
