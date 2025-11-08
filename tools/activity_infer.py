import json, os
import numpy as np
import joblib

try:
    import onnxruntime as ort
except Exception:
    ort = None

# at top-level (below imports)
TARGET_T = 200

LABEL_MAP_PATH = "models/activity_onnx/label_map.json"
SCALER_PATH = "models/activity_onnx/scaler.joblib"
ONNX_PATH = "models/activity_onnx/model.onnx"

with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
    LABEL_MAP = {int(k): v for k, v in json.load(f).items()}

SCALER = joblib.load(SCALER_PATH)

def _fix_length_T(window_xyz: np.ndarray, target_t: int = TARGET_T) -> np.ndarray:
    """Pad/crop a (T,3) window to exactly target_t rows."""
    T = window_xyz.shape[0]
    if T == target_t:
        return window_xyz
    if T < target_t:
        # pad by repeating last row (safe for accelerometer streams)
        last = window_xyz[-1:]
        pad = np.repeat(last, target_t - T, axis=0)
        return np.concatenate([window_xyz, pad], axis=0)
    else:
        # crop: take the most recent target_t samples
        return window_xyz[-target_t:]

def _heuristic_predict(window_xyz: np.ndarray):
    mag = np.linalg.norm(window_xyz, axis=1)
    v = np.var(mag); mean_mag = np.mean(mag)
    if v < 0.02:
        return "sitting", 0.6
    elif mean_mag > 1.2 or v > 0.15:
        return "jogging", 0.6
    else:
        return "walking", 0.55

class ActivityInfer:
    def __init__(self):
        self.use_onnx = ort is not None and os.path.exists(ONNX_PATH)
        if self.use_onnx:
            providers = ["CPUExecutionProvider"]
            self.sess = ort.InferenceSession(ONNX_PATH, providers=providers)

    def predict_window(self, window_xyz: np.ndarray):
        # ensure correct length first
        window_xyz = _fix_length_T(window_xyz, TARGET_T)

        X = SCALER.transform(window_xyz)   # (T,3)
        X = np.expand_dims(X.T, 0)   
        if self.use_onnx:
            inp = {self.sess.get_inputs()[0].name: X.astype(np.float32)}
            out = self.sess.run(None, inp)[0]  # (1, num_classes)
            probs = _softmax(out[0])
            idx = int(np.argmax(probs))
            return LABEL_MAP[idx], float(probs[idx]), {LABEL_MAP[i]: float(p) for i, p in enumerate(probs)}
        else:
            lab, conf = _heuristic_predict(window_xyz)
            probs = {k: (0.8 if k == lab else 0.1) for k in LABEL_MAP.values()}
            return lab, conf, probs

def _softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)
