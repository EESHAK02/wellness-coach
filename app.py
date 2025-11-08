import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from agent.policy import run_agent

st.set_page_config(page_title="AI Wellness Coach", page_icon="🧘", layout="wide")
st.title("AI Wellness Coach")

st.sidebar.header("Inputs")
st.sidebar.markdown("Upload **accelerometer CSV** with columns: `time_s, ax, ay, az`.")
uploaded = st.sidebar.file_uploader("Accel CSV", type=["csv"])
fs = st.sidebar.number_input("Sampling rate (Hz)", min_value=1, max_value=200, value=50, step=1)

ibi_up = st.sidebar.file_uploader("Optional IBI (ms) CSV", type=["csv"])
use_ollama = st.sidebar.toggle("Use Ollama (local only)", value=False, help="Enable if running locally with Ollama.")
ollama_model = st.sidebar.text_input("Ollama model", value="llama3.1:8b")

run_btn = st.sidebar.button("Analyze")

def plot_activity(ax, t, mag):
    ax.plot(t/60.0, mag)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("|accel| (a.u.)")
    ax.grid(True, alpha=0.3)

if run_btn and uploaded:
    df = pd.read_csv(uploaded)
    if not set(["time_s","ax","ay","az"]).issubset(df.columns):
        st.error("CSV must contain columns: time_s, ax, ay, az")
        st.stop()

    accel = df[["ax","ay","az"]].values.astype(float)
    accel = np.nan_to_num(accel, nan=0.0, posinf=0.0, neginf=0.0)

    ibi = None
    if ibi_up:
        ibi_df = pd.read_csv(ibi_up)
        col = "ibi_ms" if "ibi_ms" in ibi_df.columns else ibi_df.columns[0]
        ibi = ibi_df[col].dropna().values.astype(float).tolist()

    coach_text, trace = run_agent(accel, fs=int(fs), ibi_ms=ibi, use_ollama=use_ollama, ollama_model=ollama_model)

    col1, col2 = st.columns([2,1])

    with col1:
        st.subheader("Activity Overview")
        fig, ax = plt.subplots()
        mag = np.linalg.norm(accel, axis=1)
        t = df["time_s"].values
        plot_activity(ax, t, mag)
        st.pyplot(fig)

        st.markdown("#### Segments")
        segs = trace["segments"]
        if segs:
            seg_df = pd.DataFrame(segs)
            seg_df["dur_min"] = (seg_df["end"] - seg_df["start"]) / 60.0
            st.dataframe(seg_df[["start","end","dur_min","label","conf"]], use_container_width=True)
        else:
            st.info("No segments detected (short recording?)")

    with col2:
        st.subheader("Coach Note")
        st.write(coach_text)

        st.markdown("#### HRV")
        st.json(trace["hrv"])

        st.markdown("#### How I Decided")
        st.json({
            "summary": trace["summary"],
            "rag_query": trace["rag_query"],
            "tips_files": [t["file"] for t in trace["tips"]],
            "used_ollama": trace["used_ollama"]
        })
else:
    st.info("Upload data and click **Analyze**")

st.caption("This is a wellness demo; not medical advice.")
