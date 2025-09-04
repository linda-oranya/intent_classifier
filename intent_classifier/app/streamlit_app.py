import os, sys, time, traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Aurora – Intent Classifier", page_icon="⚡", layout="centered")
st.title("Aurora – Customer Intent Classifier")
st.caption("Lightweight TF-IDF + linear model • CPU-only • ms latency")
def find_project_root():
    here = Path(__file__).resolve()
    candidates = [
        here.parent,                 
        here.parent.parent,         
        here.parent.parent.parent,
    ]
    for p in candidates:
        if (p / "src" / "aurora_utils.py").exists():
            return p
    return here.parent.parent # this handles repo root

ROOT = find_project_root()
SRC = ROOT / "src"
MODELS_DIR = ROOT / "models"
if SRC.exists():
    sys.path.insert(0, str(SRC))

au_import_error = None
try:
    import aurora_utils
except Exception as e:
    au_import_error = e

@st.cache_resource
def list_model_paths(models_dir: Path):
    if not models_dir.exists():
        return []
    return sorted(models_dir.glob("*.pkl"))

model_paths = list_model_paths(MODELS_DIR)

with st.sidebar:
    st.subheader("Model selection")
    if model_paths:
        options = {p.name: p for p in model_paths}
        names = list(options.keys())
        PREFERRED = "improved_svm_wc.pkl"
        default_idx = names.index(PREFERRED) if PREFERRED in names else 0
        selected_name = st.selectbox("Choose model", names, index=default_idx, key="model_select")
        selected_path = options[selected_name]
    else:
        st.warning("No models in ./models. Upload one below.")
        selected_path = None

    up = st.file_uploader("Upload model (.pkl)", type=["pkl"])
    if up is not None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        uploaded_path = MODELS_DIR / up.name
        with open(uploaded_path, "wb") as f:
            f.write(up.read())
        st.success(f"Uploaded: {uploaded_path.name}")
        st.experimental_rerun()


@st.cache_resource
def load_model_by_path(p: str):
    return joblib.load(p)

pipe = None
load_err = None
if selected_path is not None:
    try:
        pipe = load_model_by_path(str(selected_path))
    except Exception as e:
        load_err = e

with st.sidebar:
    st.write("Selected:", str(selected_path) if selected_path else "None")
    if load_err:
        st.error("Model load error")
        st.exception(load_err)


with st.sidebar:
    st.subheader("Debug")
    st.write("Project root:", str(ROOT))
    st.write("Models dir exists:", MODELS_DIR.exists())
    st.write("Found models:", [p.name for p in MODELS_DIR.glob('*.pkl')] if MODELS_DIR.exists() else [])
    if au_import_error:
        st.error("aurora_utils import error")
        st.exception(au_import_error)
    if load_err:
        with st.expander("Model load errors"):
            for item in load_err:
                st.write(item)

if pipe is None:
    st.warning("No model loaded. Upload a model .pkl (exported with joblib) or place one in ./models/")
    up = st.file_uploader("Upload model (.pkl)", type=["pkl"])
    if up is not None:
        try:
            tmp_path = MODELS_DIR / "_uploaded.pkl"
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            with open(tmp_path, "wb") as f:
                f.write(up.read())
            pipe = joblib.load(tmp_path)
            model_path = tmp_path
            st.success("Model uploaded & loaded.")
        except Exception as e:
            st.error("Failed to load uploaded model")
            st.exception(e)


text = st.text_area("Paste a message/query", height=140, placeholder="e.g., I need to cancel order ABC123")
n_runs = st.slider("Latency runs (median over N)", 5, 200, 25)

predict_btn = st.button("Predict")

if predict_btn:
    if not text.strip():
        st.warning("Please paste a message.")
    elif pipe is None:
        st.error("No model available. Choose one in the sidebar or upload.")
    else:
        _ = pipe.predict(pd.Series([text]))

        times = []
        pred = None
        for _ in range(n_runs):
            t0 = time.perf_counter()
            pred = pipe.predict(pd.Series([text]))[0]
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)

        p50 = float(np.median(times))
        p95 = float(np.percentile(times, 95))

        st.success(f"**Predicted intent:** `{pred}`")
        c1, c2 = st.columns(2)
        with c1: st.metric("Latency p50 (ms)", f"{p50:.2f}")
        with c2: st.metric("Latency p95 (ms)", f"{p95:.2f}")


        with st.expander("Details"):
            if selected_path:
                size_mb = os.path.getsize(selected_path) / 1e6
                st.write("Model file:", selected_path.name, f"({size_mb:.2f} MB)")
                supports_proba = hasattr(pipe, "predict_proba")
            st.write("Probabilities:", "Yes" if supports_proba else "No")


st.markdown("---")
st.caption("If the page is blank, check the sidebar for import/load errors and ensure `src/aurora_utils.py` and `models/*.pkl` exist.")
