# =====================================================
# DATA LOADER — model, geojson, and yearly npy loading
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
    return load_model(str(BUNDLE / "model.pt"))


@st.cache_data
def load_geojson():
    with (BUNDLE / "maharashtra_districts.geojson").open(encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_year_data(year: int):
    return (
        np.load(DATA / f"X_{year}.npy", mmap_mode="r"),
        np.load(DATA / f"y_{year}.npy", mmap_mode="r"),
        np.load(DATA / f"mask_{year}.npy", mmap_mode="r"),
    )