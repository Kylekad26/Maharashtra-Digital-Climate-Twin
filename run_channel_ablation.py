"""Obsolete: written for the previous model.

Offline script, not imported by the app.
"""
import json
import time
import numpy as np
from data_loader import get_model, load_year_data
from ui_ready_bundle.model_inference import predict, STATS
from whatif_logic import CHANNEL_MAP
from district_logic import VARIABLES

def main():
    print("Loading model and 2022 data...")
    model = get_model()
    year = 2022
    x_data, y_data, mask_data = load_year_data(year)
    
    n_samples = len(y_data)
    channels_to_ablate = [3, 4, 5, 6, 7, 8]
    
    # Track errors (absolute errors summed across valid cells)
    # Dictionary mapping config (baseline or channel idx) to variable to [sum_abs_err, sum_valid_cells]
    metrics = {
        "baseline": {v: [0.0, 0] for v in VARIABLES}
    }
    for c in channels_to_ablate:
        metrics[c] = {v: [0.0, 0] for v in VARIABLES}
        
    start_time = time.time()
    
    for i in range(n_samples):
        X_sample = x_data[i]
        actual = y_data[i]
        mask = mask_data[i]
        valid_cells = np.asarray(mask, dtype=bool)
        
        if not np.any(valid_cells):
            continue
            
        actual_arr = np.asarray(actual, dtype=float)
        
        # Denormalize actuals
        # actual_arr shape: (3, 27, 37)
        denorm_actual = np.zeros_like(actual_arr)
        for v_idx, var in enumerate(VARIABLES):
            denorm_actual[v_idx] = actual_arr[v_idx] * STATS[var]["std"] + STATS[var]["mean"]
            
        # Helper to compute errors
        def compute_err(config_key, pred_dict):
            for v_idx, var in enumerate(VARIABLES):
                pred_arr = np.asarray(pred_dict[var])
                abs_err = np.abs(pred_arr - denorm_actual[v_idx])
                # Only sum over valid cells
                sum_err = np.sum(abs_err[valid_cells])
                count_valid = np.sum(valid_cells)
                
                metrics[config_key][var][0] += sum_err
                metrics[config_key][var][1] += count_valid
                
        # 1. Baseline
        base_pred = predict(model, X_sample)
        compute_err("baseline", base_pred)
        
        # 2. Ablations
        for c in channels_to_ablate:
            X_copy = X_sample.copy()
            X_copy[:, c, :, :] = 0.0
            pred = predict(model, X_copy)
            compute_err(c, pred)
            
        if (i + 1) % 50 == 0 or (i + 1) == n_samples:
            elapsed = time.time() - start_time
            print(f"Processed {i+1}/{n_samples} samples... (Elapsed: {elapsed:.1f}s)")
            
    print("\nProcessing complete. Computing MAEs...")
    
    # Compute MAEs
    baseline_maes = {}
    for var in VARIABLES:
        baseline_maes[var] = metrics["baseline"][var][0] / metrics["baseline"][var][1]
        
    results = {
        "baseline": baseline_maes,
        "channels": {}
    }
    
    for c in channels_to_ablate:
        name = CHANNEL_MAP[c]["name"]
        res = {"name": name}
        for var in VARIABLES:
            mae = metrics[c][var][0] / metrics[c][var][1]
            deg = mae - baseline_maes[var]
            res[f"{var}_degradation"] = deg
        results["channels"][str(c)] = res
        
    out_file = "ui_ready_bundle/channel_ablation.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
        
    print(f"\nSaved results to {out_file}\n")
    print("=== Ablation Summary ===")
    print(f"Baseline MAE: Tmax={baseline_maes['tmax']:.3f}°C, Tmin={baseline_maes['tmin']:.3f}°C, Rain={baseline_maes['rain']:.3f}mm")
    print("-" * 60)
    print(f"{'Channel':<20} | {'Tmax Deg':>10} | {'Tmin Deg':>10} | {'Rain Deg':>10}")
    print("-" * 60)
    
    for c in channels_to_ablate:
        res = results["channels"][str(c)]
        print(f"{res['name']:<20} | {res['tmax_degradation']:>10.3f} | {res['tmin_degradation']:>10.3f} | {res['rain_degradation']:>10.3f}")

if __name__ == "__main__":
    main()
