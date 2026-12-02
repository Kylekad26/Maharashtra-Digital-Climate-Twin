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
from typing import Any, Dict, List, Tuple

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
    load_rain_scale_k,
    load_stats,
    load_talukas_geojson,
)
from dashboard.common.district_logic import VARIABLE_INDEX, WINDOW_DAYS, build_grid_assignment
from ui_ready_bundle.model_inference import predict

# ---- Helpers ----
def _perturbed_window(X_orig: np.ndarray, scenario_var: str, amount: float, scope: str) -> np.ndarray:
    """Copy of the input window with `amount` added to one variable, on land cells only.

    The change is applied in physical units, then converted back to the network's normalised units.
    """
    var_idx = VARIABLE_INDEX[scenario_var]
    stats = load_stats()
    target_mean = float(stats["target_mean"][var_idx])
    target_std = float(stats["target_std"][var_idx])
    land_mask = load_land_mask()
    day_slice = slice(-1, None) if scope == "Yesterday only" else slice(0, WINDOW_DAYS)

    X_scen = X_orig.copy()
    phys = X_scen[day_slice, var_idx] * target_std + target_mean
    phys[:, land_mask] += amount
    if scenario_var == "rain":
        phys[:, land_mask] = np.clip(phys[:, land_mask], 0.0, None)  # rain cannot go below zero
    X_scen[day_slice, var_idx] = (phys - target_mean) / target_std
    return X_scen


def _cell_table(base_pred: Dict[str, Any], scen_pred: Dict[str, Any]) -> Tuple[pd.DataFrame, List[str]]:
    """Per-cell baseline, scenario and change columns; also returns the names of those columns."""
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
    return cells, list(cell_data.keys())


def _district_summaries(cells: pd.DataFrame, keys: List[str], districts: List[str]) -> pd.DataFrame:
    """Area-weighted district averages of the per-cell columns."""
    overlap = load_cell_district_overlap()
    merged = overlap.merge(cells[["row", "col"] + keys], on=["row", "col"], how="inner")

    rows = []
    for d in districts:
        d_sub = merged[merged["district"] == d]
        total_w = d_sub["area_fraction"].sum()
        d_dict = {"district": d}
        if total_w > 0:
            for k in keys:
                d_dict[k] = float((d_sub[k] * d_sub["area_fraction"]).sum() / total_w)
        else:
            # Mumbai and similar districts have no cell centre of their own
            match = cells[cells["district"] == d]
            for k in keys:
                d_dict[k] = float(match[k].mean()) if not match.empty else 0.0
        rows.append(d_dict)
    return pd.DataFrame(rows)


def _taluka_summaries(cells: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    """Area-weighted taluka averages of the per-cell columns, joined to each taluka's name and district."""
    overlap = load_cell_taluka_overlap()
    merged = overlap.merge(cells[["row", "col"] + keys], on=["row", "col"], how="inner")

    summary_rows = []
    for t_id, grp in merged.groupby("taluka_id"):
        tot_w = grp["area_fraction"].sum()
        t_dict = {"taluka_id": int(t_id)}
        for k in keys:
            t_dict[k] = float((grp[k] * grp["area_fraction"]).sum() / tot_w) if tot_w > 0 else 0.0
        summary_rows.append(t_dict)

    meta_rows = []
    for f in load_talukas_geojson()["features"]:
        p = f["properties"]
        meta_rows.append({
            "taluka_id": int(p["taluka_id"]),
            "taluka": p["taluka"],
            "district": p["current_district"],
            "area_km2": float(p.get("area_km2", 0.0)),
        })
    return pd.DataFrame(meta_rows).merge(pd.DataFrame(summary_rows), on="taluka_id", how="left")


# ---- Cached loaders ----
@st.cache_data(show_spinner=False)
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
        scope: 'Yesterday only' or 'The last 7 days'.
        apply_rain_scale: Whether the rain multiplier toggle is active.

    Returns:
        Dict with keys: cells, district_df, taluka_df, statewide_delta.
    """
    models = get_model()
    rain_scale = load_rain_scale_k() if apply_rain_scale else None

    X_orig = np.array(load_cube9_ui()[day_idx : day_idx + WINDOW_DAYS], dtype=np.float32)  # (7, 9, 67, 91)
    X_scen = _perturbed_window(X_orig, scenario_var, amount, scope)
    base_pred = predict(models, X_orig, rain_scale=rain_scale)
    scen_pred = predict(models, X_scen, rain_scale=rain_scale)

    cells, keys = _cell_table(base_pred, scen_pred)
    land_mask = load_land_mask()
    statewide_delta = {}
    for v in ["tmax", "tmin", "rain"]:
        diff_grid = np.array(scen_pred[v], dtype=float) - np.array(base_pred[v], dtype=float)
        statewide_delta[v] = float(diff_grid[land_mask].mean())

    return {
        "cells": cells,
        "district_df": _district_summaries(cells, keys, load_meta()["districts"]),
        "taluka_df": _taluka_summaries(cells, keys),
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
