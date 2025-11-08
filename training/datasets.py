import os, re
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

WISDM_COLS = ["user", "activity", "timestamp", "ax", "ay", "az"]

def load_wisdm(raw_path: str) -> pd.DataFrame:
    rows = []
    with open(raw_path, "r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            ln = ln.strip().rstrip(";")
            if not ln:
                continue
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) < 6:
                continue
            user, act, ts, x, y, z = parts[:6]
            try:
                rows.append((int(user), act, int(ts), float(x), float(y), float(z)))
            except Exception:
                z = re.sub(r"[^0-9\.\-eE]", "", z)
                try:
                    rows.append((int(user), act, int(ts), float(x), float(y), float(z)))
                except Exception:
                    continue
    df = pd.DataFrame(rows, columns=WISDM_COLS)
    df = df.sort_values(["user", "timestamp"]).reset_index(drop=True)
    return df

def window_by_count(df: pd.DataFrame, window_len=200, stride=100, min_frac=0.9):
    X, y, groups = [], [], []
    for uid, g in df.groupby("user", sort=False):
        g = g.dropna(subset=["ax","ay","az"]).reset_index(drop=True)
        acts = g["activity"].values
        ax = g["ax"].values; ay = g["ay"].values; az = g["az"].values
        T = len(g)
        for s in range(0, max(0, T - window_len + 1), stride):
            sl = slice(s, s + window_len)
            if np.isfinite(ax[sl]).mean() < min_frac:
                continue
            lab = majority_label(acts[sl])
            X.append(np.stack([ax[sl], ay[sl], az[sl]], axis=-1))  # (T,3)
            y.append(lab)
            groups.append(uid)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    groups = np.asarray(groups)
    return X, y, groups

def majority_label(labels):
    vals, cnts = np.unique(labels, return_counts=True)
    return vals[np.argmax(cnts)]

def label_map_from_y(y):
    uniq = sorted(list(np.unique(y)))
    return {i: lab for i, lab in enumerate(uniq)}

def encode_y(y, label_map):
    inv = {v:k for k,v in label_map.items()}
    return np.array([inv[v] for v in y], dtype=np.int64)

def subject_split(X, y, groups, test_size=0.2, random_state=42):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    idx_tr, idx_te = next(gss.split(X, y, groups))
    return idx_tr, idx_te
