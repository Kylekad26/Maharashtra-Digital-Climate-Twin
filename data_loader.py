# =====================================================
# DATA LOADER — model, geojson, and bundle v2 npy loading
# =====================================================
import json
from pathlib import Path
import numpy as np
import streamlit as st
from ui_ready_bundle.model_inference import load_model

ROOT = Path(__file__).parent
BUNDLE = ROOT / "ui_ready_bundle"
DATA = BUNDLE / "data"


@st.cache_resource
def get_model():
    """Load the 8-model ResUNet ensemble for what-if scenarios."""
    return load_model(str(BUNDLE / "model.pt"))


@st.cache_data
def load_geojson():
    """Load Maharashtra district boundary geojson."""
    with (BUNDLE / "maharashtra_districts.geojson").open(encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_cells_geojson():
    """Load the 2628 grid cell polygons geojson."""
    with (DATA / "cells.geojson").open(encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_meta():
    """Load bundle metadata (districts, grid specifications, rain scale)."""
    with (DATA / "meta.json").open(encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_forecast_data():
    """Load forecast array [T, 3, 67, 91] (physical units, north-up)."""
    return np.load(DATA / "forecast.npy", mmap_mode="r")


@st.cache_resource
def load_actual_data():
    """Load actual target array [T, 3, 67, 91] (ERA5-Land physical units, north-up)."""
    return np.load(DATA / "actual.npy", mmap_mode="r")


@st.cache_resource
def load_cube9_ui():
    """Load normalized input cube [T+7, 9, 67, 91] for what-if scenarios."""
    return np.load(DATA / "cube9_ui.npy", mmap_mode="r")


@st.cache_data
def load_mask():
    """Load boolean mask [67, 91] where True indicates Maharashtra land."""
    return np.load(DATA / "mask.npy")


@st.cache_data
def load_district_id():
    """Load district index grid [67, 91] (-1 for outside cells)."""
    return np.load(DATA / "district_id.npy")


@st.cache_data
def load_cell_skill():
    """Load cell skill metrics array."""
    return np.load(DATA / "cell_skill.npy", mmap_mode="r")