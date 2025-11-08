import numpy as np, os, json, requests
from tools.activity_infer import ActivityInfer
from tools.hrv_features import compute_hrv, hrv_quality
from tools.tips_rag import TipsRAG

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

def _segment_activity(accel_xyz, fs, win_sec=5, stride_sec=2):
    infer = ActivityInfer()
    T = accel_xyz.shape[0]
    win = int(win_sec*fs); stride = int(stride_sec*fs)
    out = []
    for s in range(0, max(1, T-win+1), stride):
        w = accel_xyz[s:s+win]
        label, conf, _ = infer.predict_window(w)
        out.append({"start": s/fs, "end": (s+win)/fs, "label": label, "conf": conf})
    return out

def _summarize_segments(segments):
    total = sum([seg["end"]-seg["start"] for seg in segments]) if segments else 0.0
    by_label = {}
    for seg in segments:
        d = seg["end"] - seg["start"]
        by_label[seg["label"]] = by_label.get(seg["label"], 0.0) + d
    major = max(by_label, key=by_label.get) if by_label else None
    return {"total_minutes": total/60, "durations": by_label, "dominant": major}

def _ollama_generate(prompt, model="llama3.1:8b", temperature=0.3):
    try:
        r = requests.post(f"{OLLAMA_URL}/api/generate",
                          json={"model": model, "prompt": prompt, "options":{"temperature":temperature}},
                          timeout=60)
        r.raise_for_status()
        return r.json().get("response","").strip()
    except Exception:
        return None

def run_agent(accel_xyz, fs, ibi_ms=None, use_ollama=False, ollama_model="llama3.1:8b"):
    segments = _segment_activity(accel_xyz, fs)
    summary = _summarize_segments(segments)

    hrv_metrics = {"RMSSD": None, "SDNN": None}
    recovery_flag = None
    if ibi_ms is not None and len(ibi_ms) >= 4:
        hrv_metrics = compute_hrv(ibi_ms)
        recovery_flag = hrv_quality(ibi_ms)

    q = []
    dom = summary.get("dominant")
    if dom: q.append(f"dominant activity {dom}")
    if recovery_flag == "low_recovery": q.append("low HRV recovery")
    if (summary.get("durations",{}).get("sitting",0) / 60) > 60:
        q.append("long sedentary period")
    if not q: q.append("general wellness tips")
    query = ", ".join(q)

    rag = TipsRAG("tips")
    tips = rag.retrieve(query, k=3)

    plan = _compose_plan(summary, hrv_metrics, recovery_flag, tips)

    if use_ollama:
        prompt = (
            "You are a concise wellness coach. Rewrite the following plan into 3 bullet actions with brief rationale. "
            "Avoid medical claims.\n\n"
            f"SUMMARY: {json.dumps(summary)}\n"
            f"HRV: {json.dumps(hrv_metrics)} (flag={recovery_flag})\n"
            f"TIPS: {json.dumps(tips)}\n"
            f"PLAN:\n{plan}\n"
        )
        out = _ollama_generate(prompt, model=ollama_model)
        if out: plan = out

    trace = {
        "segments": segments,
        "summary": summary,
        "hrv": {"metrics": hrv_metrics, "flag": recovery_flag},
        "rag_query": query,
        "tips": tips,
        "used_ollama": bool(use_ollama),
    }
    return plan, trace

def _compose_plan(summary, hrv_metrics, recovery_flag, tips):
    acts = summary.get("durations", {})
    total = summary.get("total_minutes", 0)
    lines = []
    lines.append(f"Total tracked: {total:.1f} min. Dominant: {summary.get('dominant')}.")
    if recovery_flag == "low_recovery":
        lines.append("HRV suggests low recovery; aim for gentle activity + hydration.")
    if acts.get("sitting", 0) > 60*1:
        lines.append("Long sedentary block detected; insert short walks or stretch breaks.")
    for t in tips[:3]:
        lines.append(f"- Tip ({t['file']}): {t['snippet'][:140]}...")
    lines.append("Plan: 20–30 min easy walk, 2L water today, lights-out target +30 min earlier.")
    return "\n".join(lines)
