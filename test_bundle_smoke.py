#!/usr/bin/env python3
"""
Smoke test for Maharashtra Digital Twin bundle v2 migration.
No Streamlit dependencies invoked.
"""
from datetime import date
import numpy as np

from district_logic import (
    date_to_index,
    index_to_date,
    build_grid_assignment,
    district_summary,
    FIRST_DATE,
    LAST_DATE,
)
from data_loader import (
    load_forecast_data,
    load_cube9_ui,
    load_meta,
)
from ui_ready_bundle.model_inference import load_model, predict


def test_smoke():
    print("=== Running Bundle v2 Smoke Test ===")
    
    # 1. Test date conversions
    target_date = date(2025, 5, 21)
    idx = date_to_index(target_date)
    print(f"date_to_index({target_date}) = {idx}")
    assert idx == 1236, f"Expected 1236, got {idx}"
    assert index_to_date(1236) == target_date, f"Expected {target_date}, got {index_to_date(1236)}"
    
    # Out of range date checks
    try:
        date_to_index(date(2021, 12, 31))
        assert False, "Should have raised ValueError for date before 2022-01-01"
    except ValueError:
        pass

    try:
        date_to_index(date(2026, 9, 25))
        assert False, "Should have raised ValueError for date after 2026-09-24"
    except ValueError:
        pass
    print("✓ Date index conversion and bounds checking passed.")

    # 2. Test cell count
    grid_df = build_grid_assignment()
    cell_count = len(grid_df)
    print(f"Cell count: {cell_count}")
    assert cell_count == 2628, f"Expected 2628 cells, got {cell_count}"
    print("✓ Cell count (2628) assertion passed.")

    # 3. Test district count and summary
    summary_df, cells_df = district_summary(idx)
    district_count = len(summary_df)
    print(f"District count: {district_count}")
    assert district_count == 36, f"Expected 36 districts, got {district_count}"
    print("✓ District count (36) assertion passed.")

    # 4. Check Mumbai fallback handling
    mumbai_row = summary_df[summary_df["district"] == "MUMBAI"]
    assert not mumbai_row.empty, "MUMBAI missing from summary!"
    assert mumbai_row["approximate"].values[0] == True, "MUMBAI should be marked approximate=True"
    assert "approximate (nearest 11 km cell)" in mumbai_row["note"].values[0]
    print(f"✓ Mumbai fallback verified: tmax={mumbai_row['tmax'].values[0]:.2f}°C, note='{mumbai_row['note'].values[0]}'")

    # 5. Test rain-scale toggle
    meta = load_meta()
    rain_scale_k = float(meta.get("rain_scale_k", 1.164))
    summary_scaled, _ = district_summary(idx, apply_rain_scale=True)
    # Check that scaled rain equals unscaled rain * rain_scale_k (where rain > 0)
    unscaled_rain = summary_df["rain"].values
    scaled_rain = summary_scaled["rain"].values
    ratio = np.where(unscaled_rain > 0.01, scaled_rain / unscaled_rain, rain_scale_k)
    assert np.allclose(ratio, rain_scale_k, atol=1e-3), "Rain scale toggle mismatch"
    print("✓ Rain scale toggle verified.")

    # 6. Test forecast.npy[1236] equals predict() on cube9_ui[1236:1243] within 0.01
    print("Loading model and checking forecast vs predict on sample 1236...")
    models = load_model("ui_ready_bundle/model.pt")
    forecast_data = load_forecast_data()
    cube9_data = load_cube9_ui()

    fc_sample = forecast_data[idx]  # (3, 67, 91)
    X_window = cube9_data[idx : idx + 7]  # (7, 9, 67, 91)
    pred = predict(models, X_window)

    for i, var in enumerate(["tmax", "tmin", "rain"]):
        pred_arr = np.array(pred[var])
        fc_arr = fc_sample[i]
        diff = np.abs(pred_arr - fc_arr).max()
        print(f"  {var} max absolute diff: {diff:.6e}")
        assert diff <= 0.01, f"{var} difference {diff} exceeds 0.01 tolerance!"
    print("✓ Forecast vs predict match assertion passed (diff <= 0.01).")

    print("\n🎉 ALL SMOKE TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    test_smoke()
