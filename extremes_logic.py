import pandas as pd
import numpy as np
from data_loader import load_year_data
from district_logic import date_for_sample, VARIABLES
from ui_ready_bundle.model_inference import STATS

def flag_extreme_days(year: int, grid_assignment: pd.DataFrame) -> pd.DataFrame:
    x, y_data, mask_data = load_year_data(year)
    all_district_days = []
    
    for sample_index in range(len(y_data)):
        actual = y_data[sample_index]
        mask = mask_data[sample_index]
        
        actual_arr = np.asarray(actual, dtype=float)
        # Denormalize
        actual_vals = np.stack(
            [actual_arr[i] * STATS[v]["std"] + STATS[v]["mean"] for i, v in enumerate(VARIABLES)],
            axis=0,
        ).reshape(3, -1).T
        
        valid = np.asarray(mask).reshape(-1).astype(bool)
        
        cells = grid_assignment.copy()
        cells["valid"] = valid
        
        for i, v in enumerate(VARIABLES):
            cells[v] = actual_vals[:, i]
            
        cells = cells[cells["valid"] & cells["district"].notna()]
        
        if cells.empty:
            continue
            
        summary = cells.groupby("district", as_index=False)[list(VARIABLES)].mean()
        
        current_date = date_for_sample(year, sample_index)
        summary["date"] = current_date
        summary["month"] = current_date.month
        
        # Flagging logic
        summary["is_heatwave_day"] = (summary["tmax"] >= 40.0).astype("boolean")
        
        def get_rain_cat(r):
            if r >= 204.4:
                return "extremely_heavy"
            elif r >= 115.6:
                return "very_heavy"
            elif r >= 64.5:
                return "heavy"
            return None
            
        summary["rain_category"] = summary["rain"].apply(get_rain_cat)
        
        all_district_days.append(summary[["district", "date", "month", "tmax", "rain", "is_heatwave_day", "rain_category"]])
        
    if not all_district_days:
        return pd.DataFrame(columns=["district", "date", "month", "tmax", "rain", "is_heatwave_day", "rain_category"])
        
    return pd.concat(all_district_days, ignore_index=True)


def monthly_extreme_counts(daily_df: pd.DataFrame, all_districts=None) -> pd.DataFrame:
    if daily_df.empty:
        return pd.DataFrame(columns=["district", "month", "heatwave_days", "heavy_rain_days", "very_heavy_rain_days", "extremely_heavy_rain_days"])
        
    df = daily_df.copy()
    
    # Create booleans for each rain category
    df["heavy_rain_days"] = df["rain_category"] == "heavy"
    df["very_heavy_rain_days"] = df["rain_category"] == "very_heavy"
    df["extremely_heavy_rain_days"] = df["rain_category"] == "extremely_heavy"
    
    # We rename for the groupby
    df["heatwave_days"] = df["is_heatwave_day"]
    
    agg = df.groupby(["district", "month"], as_index=False)[
        ["heatwave_days", "heavy_rain_days", "very_heavy_rain_days", "extremely_heavy_rain_days"]
    ].sum()
    
    # Zero-fill missing district x month combinations
    if all_districts is None:
        all_districts = df["district"].dropna().unique()
    
    idx = pd.MultiIndex.from_product([all_districts, range(1, 13)], names=["district", "month"])
    agg = agg.set_index(["district", "month"]).reindex(idx, fill_value=0).reset_index()
    
    return agg


if __name__ == "__main__":
    from data_loader import load_geojson
    from district_logic import build_grid_assignment
    
    geojson = load_geojson()
    grid_assignment = build_grid_assignment(geojson)
    
    year_to_test = 2024 # Use 2024 for a full year of actuals
    daily_df = flag_extreme_days(year_to_test, grid_assignment)
    monthly_df = monthly_extreme_counts(daily_df)
    
    print("SPOT CHECK FOR 2024")
    
    # Check known hot district: Nagpur, Chandrapur, Akola
    for d in ["nagpur", "chandrapur", "akola"]:
        print(f"\\n--- {d.title()} Heatwaves ---")
        dist_df = monthly_df[monthly_df["district"] == d.upper()]
        print(dist_df[["month", "heatwave_days"]].to_string(index=False))
        
    # Check known monsoon heavy district: Ratnagiri, Raigad
    for d in ["ratnagiri", "raigad"]:
        print(f"\\n--- {d.title()} Heavy Rain ---")
        dist_df = monthly_df[monthly_df["district"] == d.upper()]
        cols = ["month", "heavy_rain_days", "very_heavy_rain_days", "extremely_heavy_rain_days"]
        print(dist_df[cols].to_string(index=False))
