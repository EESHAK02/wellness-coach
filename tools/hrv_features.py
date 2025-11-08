import numpy as np

def compute_hrv(ibi_ms):
    ibi = np.asarray(ibi_ms, dtype=float)
    if len(ibi) < 4:
        return {"RMSSD": None, "SDNN": None}
    diff = np.diff(ibi)
    rmssd = np.sqrt(np.mean(diff**2))
    sdnn = np.std(ibi)
    return {"RMSSD": float(rmssd), "SDNN": float(sdnn)}

def hrv_quality(ibi_ms):
    m = compute_hrv(ibi_ms)
    if m["RMSSD"] is None:
        return "insufficient"
    if m["RMSSD"] < 20:
        return "low_recovery"
    elif m["RMSSD"] < 40:
        return "moderate"
    else:
        return "good"
