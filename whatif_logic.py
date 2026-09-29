import numpy as np
from ui_ready_bundle.model_inference import predict

# Mapping of channels and their eligibility for what-if scenarios
CHANNEL_MAP = {
    0: {"name": "tmax_history", "confidence": "confirmed"},
    1: {"name": "tmin_history", "confidence": "confirmed"},
    2: {"name": "rain_history", "confidence": "confirmed"},
    3: {"name": "skin_temperature", "confidence": "inferred"},
    4: {"name": "soil_moisture", "confidence": "inferred"},
    5: {"name": "wind_u_or_speed", "confidence": "inferred"},
    6: {"name": "wind_v_or_gust", "confidence": "inferred"},
    7: {"name": "surface_pressure", "confidence": "inferred"},
    8: {"name": "dewpoint_temperature", "confidence": "inferred"},
}

CHANNEL_DISPLAY = {
    4: {"label": "Soil Moisture", "help": "How much water is in the ground. Wetter soil generally cools the air above it and can increase local rainfall."},
    5: {"label": "Wind Strength", "help": "How strong the wind is blowing. Affects how quickly heat and moisture move across an area."},
    6: {"label": "Wind Direction Shift", "help": "A change in which way the wind is blowing, separate from its strength."},
    8: {"label": "Air Humidity (Dewpoint)", "help": "A measure of how much moisture is in the air. Higher values mean muggier air and a higher chance of rain."},
}

WHATIF_ELIGIBLE_CHANNELS = [4, 5, 6, 8]

def perturb_window(X_sample, channel_idx, delta):
    """
    Returns a copy of X_sample with channel_idx increased by delta across all 7 days and full grid.
    
    Args:
        X_sample (np.ndarray): Shape (7, 9, 27, 37), already normalized.
        channel_idx (int): The index of the channel to perturb.
        delta (float): Perturbation amount in normalized units (caller must convert).
        
    Note: 
        This does NOT denormalize/renormalize using STATS since STATS in 
        model_inference.py only covers tmax/tmin/rain, not the 6 auxiliary channels.
    """
    X_new = np.copy(X_sample)
    X_new[:, channel_idx, :, :] += delta
    return X_new

def run_whatif(model, X_sample, channel_idx, delta):
    baseline = predict(model, X_sample)
    perturbed = perturb_window(X_sample, channel_idx, delta)
    scenario = predict(model, perturbed)
    
    return {
        "baseline": baseline,
        "scenario": scenario,
        "delta": {
            var: np.array(scenario[var]) - np.array(baseline[var]) 
            for var in ["tmax", "tmin", "rain"]
        }
    }
