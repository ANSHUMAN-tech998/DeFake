import streamlit as st
import datetime
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import tempfile
import os
import traceback
import numpy as np
import cv2

from inference_v2 import predict_video, predict_image, get_pipeline
from sklearn.metrics import balanced_accuracy_score, precision_score


# ──────────────────────────────────────────────────────────
# PAGE CONFIG & THEME
# ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DeFake Pro · Visual V2",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@400;700;800&display=swap');
    
    :root {
        --primary: #3B82F6;
        --bg-dark: #05070A;
        --card-bg: #0D1117;
        --border: #30363D;
        --text-main: #E6EDF3;
        --accent-green: #238636;
        --accent-red: #DA3633;
        --accent-yellow: #FFC107;
    }

    .stApp { background-color: var(--bg-dark); font-family: 'Inter', sans-serif; }
    
    .header-brand {
        display: flex; align-items: center; justify-content: space-between;
        padding: 1rem 2rem; border-bottom: 1px solid var(--border);
        background: rgba(13, 17, 23, 0.8); backdrop-filter: blur(10px);
        margin-bottom: 1rem;
    }
    .logo-text { font-weight: 800; font-size: 1.5rem; color: var(--text-main); letter-spacing: -1px; }
    .logo-text span { color: var(--primary); }
    .badge { 
        font-family: 'JetBrains Mono'; font-size: 0.7rem; 
        background: rgba(59, 130, 246, 0.1); color: var(--primary);
        padding: 4px 12px; border-radius: 20px; border: 1px solid var(--primary);
    }

    .result-card {
        background: var(--card-bg); border: 1px solid var(--border);
        border-radius: 16px; padding: 1.5rem; margin-bottom: 1.5rem;
    }
    .verdict-text { font-size: 1.5rem; font-weight: 800; text-align: center; margin: 0.5rem 0; }
    .prob-bar-container { margin: 1rem 0; }
    .prob-bar-bg { 
        height: 24px; background: var(--border); border-radius: 12px; 
        position: relative; overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%; border-radius: 12px; transition: width 0.3s ease;
        background: linear-gradient(90deg, var(--accent-green), var(--accent-yellow), var(--accent-red));
    }
    .prob-bar-threshold {
        position: absolute; top: 0; bottom: 0; width: 3px; background: white;
        box-shadow: 0 0 4px rgba(0,0,0,0.5);
    }
    .prob-labels { display: flex; justify-content: space-between; margin-top: 0.5rem; font-family: 'JetBrains Mono'; font-size: 0.7rem; color: #8B949E; }

    .metric-card {
        background: var(--card-bg); border: 1px solid var(--border);
        border-radius: 12px; padding: 1rem; text-align: center;
    }
    .metric-val { font-size: 1.8rem; font-weight: 800; color: var(--text-main); line-height: 1; }
    .metric-lbl { font-family: 'JetBrains Mono'; font-size: 0.65rem; color: #8B949E; text-transform: uppercase; margin-top: 8px; }

    .warning-box {
        background: rgba(255, 193, 7, 0.1); border: 1px solid #FFC107;
        border-radius: 8px; padding: 1rem; margin: 1rem 0;
        font-family: 'JetBrains Mono'; font-size: 0.8rem; color: #FFC107;
    }
    
    .banner-box {
        background: rgba(59, 130, 246, 0.1); border: 1px solid var(--primary);
        border-radius: 8px; padding: 0.75rem; margin: 0.5rem 0;
        font-family: 'JetBrains Mono'; font-size: 0.75rem; color: var(--primary);
        text-align: center;
    }

    .notice-box {
        background: rgba(255, 193, 7, 0.1); border: 1px solid #FFC107;
        border-radius: 8px; padding: 0.75rem; margin: 0.5rem 0;
        font-family: 'JetBrains Mono'; font-size: 0.75rem; color: #FFC107;
        text-align: center;
    }

    .info-box {
        background: rgba(59, 130, 246, 0.1); border: 1px solid var(--primary);
        border-radius: 8px; padding: 0.75rem; margin: 0.5rem 0;
        font-family: 'JetBrains Mono'; font-size: 0.75rem; color: var(--primary);
        text-align: center;
    }

    .crop-strip {
        display: flex; gap: 8px; overflow-x: auto; padding: 8px 0;
    }
    .crop-item {
        flex: 0 0 auto; width: 100px; text-align: center;
    }
    .crop-img {
        width: 100%; border-radius: 4px; border: 1px solid var(--border);
    }
    .crop-idx {
        font-family: 'JetBrains Mono'; font-size: 0.65rem; color: #8B949E; margin-top: 4px;
    }
    .crop-low-conf { border-color: #FFC107; box-shadow: 0 0 4px #FFC107; }

    .stButton>button {
        width: 100%; background: var(--primary); color: white; border: none;
        border-radius: 8px; padding: 0.6rem; font-weight: 700; transition: 0.3s;
    }
    .stButton>button:hover { opacity: 0.9; transform: translateY(-1px); }
    
    .log-entry {
        background: var(--card-bg); border-left: 4px solid var(--primary);
        padding: 12px; border-radius: 4px; margin-bottom: 8px;
        border-top: 1px solid var(--border); border-right: 1px solid var(--border); border-bottom: 1px solid var(--border);
    }
    .log-entry-fake { border-left-color: var(--accent-red); }
    .log-entry-real { border-left-color: var(--accent-green); }
    .log-entry-inconclusive { border-left-color: var(--accent-yellow); }
    
    .tab-content { padding-top: 1rem; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────
# LOAD V2 PIPELINE (cached)
# ──────────────────────────────────────────────────────────
@st.cache_resource
def load_v2_pipeline():
    return get_pipeline()


# ──────────────────────────────────────────────────────────
# THRESHOLD TABLE COMPUTATION (cached)
# ──────────────────────────────────────────────────────────
@st.cache_data
def compute_threshold_table():
    """Compute video-level validation metrics across thresholds using cached features."""
    try:
        # Load validation cache
        cache_path = Path("data_v2/cache/features_val.npz")
        if not cache_path.exists():
            return None, "Validation cache not found at data_v2/cache/features_val.npz"
        
        data = np.load(cache_path)
        features = data["features"]
        labels = data["labels"]
        video_ids = data["video_ids"]
        
        # Get pipeline for scaler and head
        pipe = get_pipeline()
        
        # Scale and predict frame probabilities
        X = pipe.scaler.transform(features)
        frame_probs = pipe.head.predict_proba(X)[:, 1]
        
        # Video-level aggregation
        df = pd.DataFrame({"prob": frame_probs, "label": labels, "video_id": video_ids})
        video_df = df.groupby("video_id").agg(
            prob=("prob", "mean"), label=("label", "first")
        ).reset_index()
        
        # Compute metrics for each threshold
        
        thresholds = np.arange(0.30, 1.0, 0.05)
        rows = []
        for thresh in thresholds:
            y_pred = (video_df["prob"] >= thresh).astype(int)
            y_true = video_df["label"].astype(int)
            
            tp = ((y_pred == 1) & (y_true == 1)).sum()
            fp = ((y_pred == 1) & (y_true == 0)).sum()
            fn = ((y_pred == 0) & (y_true == 1)).sum()
            tn = ((y_pred == 0) & (y_true == 0)).sum()
            
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            bal_acc = balanced_accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, zero_division=0)
            
            rows.append({
                "threshold": round(float(thresh), 2),
                "true_positive_rate": round(float(tpr), 4),
                "false_positive_rate": round(float(fpr), 4),
                "balanced_accuracy": round(float(bal_acc), 4),
                "precision": round(float(prec), 4),
            })
        
        table_df = pd.DataFrame(rows)
        return table_df, None
    except Exception as e:
        return None, f"Error computing threshold table: {e}"


# ──────────────────────────────────────────────────────────
# TEST LOG (disabled on HF Space - uses temp file)
# ──────────────────────────────────────────────────────────
TEST_LOG_PATH = Path(tempfile.gettempdir()) / "webcam_test_log.csv"

def load_test_log() -> pd.DataFrame:
    if TEST_LOG_PATH.exists():
        return pd.read_csv(TEST_LOG_PATH)
    return pd.DataFrame(columns=[
        "timestamp", "filename", "true_label", "predicted_label", 
        "fake_probability", "verdict", "model_version", 
        "threshold_used", "source"
    ])

def save_test_log_entry(entry: dict):
    df = load_test_log()
    df = pd.concat([df, pd.DataFrame([entry])], ignore_index=True)
    df.to_csv(TEST_LOG_PATH, index=False)

def compute_log_metrics(df: pd.DataFrame) -> dict:
    if len(df) == 0:
        return {"accuracy": 0, "balanced_accuracy": 0, "total": 0, "real_count": 0, "fake_count": 0}
    known = df[df["true_label"] != "unknown"]
    if len(known) == 0:
        return {"accuracy": 0, "balanced_accuracy": 0, "total": len(df), "real_count": 0, "fake_count": 0}
    
    y_true = (known["true_label"] == "FAKE").astype(int)
    y_pred = (known["predicted_label"] == "FAKE").astype(int)
    
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    
    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "total": len(df),
        "known": len(known),
        "real_count": int((y_true == 0).sum()),
        "fake_count": int((y_true == 1).sum()),
    }


# ──────────────────────────────────────────────────────────
# HELPER: Get label color
# ──────────────────────────────────────────────────────────
def get_label_color(label: str) -> str:
    if label == "FAKE":
        return "#DA3633"
    elif label == "REAL":
        return "#238636"
    return "#FFC107"

def get_verdict_text(label: str) -> str:
    if label == "FAKE":
        return "⚠️ DEEPFAKE DETECTED"
    elif label == "REAL":
        return "✅ AUTHENTIC MEDIA"
    return "❓ INCONCLUSIVE"


# ──────────────────────────────────────────────────────────
# LOAD PIPELINE
# ──────────────────────────────────────────────────────────
pipeline = load_v2_pipeline()
default_threshold = pipeline.threshold
model_version = pipeline.model_version


# ──────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛡️ DeFake Pro V2")
    st.caption(f"Model: {model_version}")
    st.caption(f"Default threshold: {default_threshold:.3f}")
    
    st.divider()
    
    st.markdown("### ⚙️ Decision Threshold (Experimental)")
    selected_threshold = st.slider(
        "Threshold",
        min_value=0.30,
        max_value=0.95,
        value=default_threshold,
        step=0.01,
        format="%.2f",
        help="Adjust decision threshold. Default is the validated threshold from training."
    )
    
    if abs(selected_threshold - default_threshold) > 0.001:
        st.markdown('<div class="notice-box">⚠️ Not the validated threshold; for exploration only</div>', unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown("### 📊 Threshold Table (Validation Set)")
    with st.spinner("Computing threshold table..."):
        table_df, table_error = compute_threshold_table()
    
    if table_error:
        st.error(table_error)
    elif table_df is not None:
        st.dataframe(
            table_df,
            width="stretch",
            hide_index=True,
            column_config={
                "threshold": st.column_config.NumberColumn("Threshold", format="%.2f"),
                "true_positive_rate": st.column_config.NumberColumn("TPR (FAKE caught)", format="%.3f"),
                "false_positive_rate": st.column_config.NumberColumn("FPR (REAL→FAKE)", format="%.3f"),
                "balanced_accuracy": st.column_config.NumberColumn("Balanced Acc", format="%.3f"),
                "precision": st.column_config.NumberColumn("Precision", format="%.3f"),
            }
        )
        st.caption("Computed on validation split (data_v2/cache/features_val.npz). 64 videos: 52 FAKE, 12 REAL.")
        st.caption("⚠️ Tune on one part of your log, evaluate on the rest — never both on the same clips.")


# ──────────────────────────────────────────────────────────
# APP HEADER
# ──────────────────────────────────────────────────────────
st.markdown("""
<div class="header-brand">
    <div class="logo-text">DE<span>FAKE</span> PRO</div>
    <div class="badge">VISUAL V2 · FROZEN BACKBONE</div>
</div>
""", unsafe_allow_html=True)

# Research prototype banner
st.markdown("""
<div class="banner-box">
⚠️ Research prototype: frozen EfficientNet-B0 head, trained on 400 DFDC videos; not validated on webcam footage.
</div>
""", unsafe_allow_html=True)

# Upload info notice
st.markdown("""
<div class="info-box">
📁 Uploads are processed in memory and not stored. Max file size: 50 MB. Videos capped at 30 seconds.
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────
# TABS
# ──────────────────────────────────────────────────────────
tab_analyze, tab_log = st.tabs(["🔍 Analyze", "📜 Test Log (Session Only)"])


# ──────────────────────────────────────────────────────────
# ANALYZE TAB
# ──────────────────────────────────────────────────────────
with tab_analyze:
    st.markdown('<div class="tab-content">', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Upload video or image",
        type=['mp4', 'avi', 'mov', 'mkv', 'jpg', 'jpeg', 'png', 'bmp'],
        label_visibility="collapsed",
        help="Max 50 MB. Videos longer than 30s will be truncated.",
    )
    
    if uploaded_file:
        file_ext = Path(uploaded_file.name).suffix.lower()
        is_video = file_ext in ['.mp4', '.avi', '.mov', '.mkv']
        
        # Check file size
        file_size_mb = len(uploaded_file.getbuffer()) / (1024 * 1024)
        if file_size_mb > 50:
            st.error(f"File too large: {file_size_mb:.1f} MB (max 50 MB)")
            st.stop()
        
        # Preview
        preview_col, info_col = st.columns([1, 1])
        
        with preview_col:
            if is_video:
                st.video(uploaded_file)
            else:
                st.image(uploaded_file, width="stretch")
        
        with info_col:
            st.info(f"**Filename:** {uploaded_file.name}\n\n**Type:** {file_ext.upper()}\n\n**Size:** {file_size_mb:.1f} MB\n\nReady for analysis.")
            analyze_btn = st.button("🚀 ANALYZE", type="primary")
        
        if analyze_btn:
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
                tmp_file.write(uploaded_file.getbuffer())
                tmp_path = tmp_file.name
            
            try:
                with st.status("🔬 Analyzing...", expanded=True) as status:
                    if is_video:
                        st.write("Extracting frames and detecting faces...")
                        result = predict_video(tmp_path, n_sample_frames=32, max_crops=16)
                    else:
                        st.write("Detecting face...")
                        result = predict_image(tmp_path)
                    status.update(label="✅ Analysis Complete!", state="complete", expanded=False)
                
                # ──────────────────────────────────────────────────
                # DISPLAY RESULTS
                # ──────────────────────────────────────────────────
                label = result["label"]
                prob = result["fake_probability"]
                n_frames = result["n_frames_used"]
                frame_probs = result["per_frame_probs"]
                warnings_list = result["warnings"]
                face_crops = result.get("face_crops", [])
                frame_indices = result.get("frame_indices", [])
                
                # Compute verdict at both thresholds
                default_label = label
                default_prob = prob
                
                if prob is not None:
                    # Custom threshold verdict
                    margin = 0.05
                    if prob >= selected_threshold + margin:
                        custom_label = "FAKE"
                    elif prob <= selected_threshold - margin:
                        custom_label = "REAL"
                    else:
                        custom_label = "INCONCLUSIVE"
                    if n_frames < 4:
                        custom_label = "INCONCLUSIVE"
                else:
                    custom_label = "INCONCLUSIVE"
                
                v_color = get_label_color(default_label)
                custom_color = get_label_color(custom_label)
                prob_display = f"{prob:.2%}" if prob is not None else "N/A"
                
                # RESULT CARD
                st.markdown(f"""
                <div class="result-card">
                    <h2 class="verdict-text" style="color:{v_color};">{get_verdict_text(default_label)}</h2>
                    <div class="prob-bar-container">
                        <div class="prob-bar-bg">
                            <div class="prob-bar-fill" style="width: {prob*100 if prob else 0}%;"></div>
                            <div class="prob-bar-threshold" style="left: {default_threshold*100}%;"></div>
                            <div class="prob-bar-threshold" style="left: {selected_threshold*100}%; background: #FFC107;"></div>
                        </div>
                        <div class="prob-labels">
                            <span>0%</span>
                            <span>Default thresh: {default_threshold:.2f}</span>
                            <span>Custom thresh: {selected_threshold:.2f}</span>
                            <span>100%</span>
                        </div>
                        <p style="font-family:'JetBrains Mono'; font-size:0.75rem; color:#8B949E; text-align:center; margin-top:0.5rem;">
                            Fake Probability: {prob_display} &nbsp;|&nbsp; Frames Used: {n_frames}
                        </p>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Show both verdicts if different
                if default_label != custom_label:
                    st.markdown(f"""
                    <div class="result-card" style="border-color: #FFC107;">
                        <h3 class="verdict-text" style="color:{custom_color};">{get_verdict_text(custom_label)} (at threshold {selected_threshold:.2f})</h3>
                        <p style="text-align:center; color:#8B949E;">
                            Default threshold ({default_threshold:.2f}): <strong style="color:{v_color};">{default_label}</strong> &nbsp;|&nbsp; 
                            Selected threshold ({selected_threshold:.2f}): <strong style="color:{custom_color};">{custom_label}</strong>
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Metrics row
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:{v_color}">{prob_display}</div><div class="metric-lbl">Fake Probability</div></div>', unsafe_allow_html=True)
                with m2:
                    st.markdown(f'<div class="metric-card"><div class="metric-val">{default_threshold:.3f}</div><div class="metric-lbl">Default Threshold</div></div>', unsafe_allow_html=True)
                with m3:
                    st.markdown(f'<div class="metric-card"><div class="metric-val">{selected_threshold:.3f}</div><div class="metric-lbl">Selected Threshold</div></div>', unsafe_allow_html=True)
                with m4:
                    st.markdown(f'<div class="metric-card"><div class="metric-val">{n_frames}</div><div class="metric-lbl">Frames Used</div></div>', unsafe_allow_html=True)
                
                # Frame-by-frame probability chart
                if frame_probs:
                    st.write("### 📊 Frame-by-Frame Probability")
                    fig = go.Figure()
                    colors = ['#DA3633' if p >= default_threshold else '#238636' for p in frame_probs]
                    fig.add_trace(go.Bar(
                        x=list(range(len(frame_probs))),
                        y=frame_probs,
                        marker_color=colors,
                        name="Fake Probability",
                        hovertemplate="Frame %{x}: %{y:.3f}<extra></extra>"
                    ))
                    # Default threshold line
                    fig.add_trace(go.Scatter(
                        x=[-0.5, len(frame_probs)-0.5],
                        y=[default_threshold, default_threshold],
                        mode='lines',
                        line=dict(color='#FFFFFF', dash='dash', width=2),
                        name=f'Default Threshold ({default_threshold:.3f})',
                        hoverinfo='skip'
                    ))
                    # Selected threshold line (if different)
                    if abs(selected_threshold - default_threshold) > 0.001:
                        fig.add_trace(go.Scatter(
                            x=[-0.5, len(frame_probs)-0.5],
                            y=[selected_threshold, selected_threshold],
                            mode='lines',
                            line=dict(color='#FFC107', dash='dot', width=2),
                            name=f'Selected Threshold ({selected_threshold:.3f})',
                            hoverinfo='skip'
                        ))
                    fig.update_layout(
                        plot_bgcolor='#0D1117',
                        paper_bgcolor='#0D1117',
                        font_color='#E6EDF3',
                        xaxis=dict(title="Frame Index", gridcolor='#30363D'),
                        yaxis=dict(title="Fake Probability", range=[0, 1], gridcolor='#30363D'),
                        margin=dict(l=40, r=20, t=30, b=40),
                        height=300,
                        showlegend=True,
                        legend=dict(
                            orientation="h",
                            yanchor="bottom",
                            y=1.02,
                            xanchor="right",
                            x=1,
                            bgcolor='rgba(13,17,23,0.8)',
                            bordercolor='#30363D'
                        )
                    )
                    st.plotly_chart(fig, width="stretch")
                
                # Face crops thumbnail strip
                if face_crops:
                    st.write("### 🖼️ Face Crops Used")
                    cols = st.columns(min(len(face_crops), 8))
                    for idx, (crop, col) in enumerate(zip(face_crops[:8], cols)):
                        with col:
                            crop_bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
                            caption = f"Frame {frame_indices[idx] if frame_indices else idx}"
                            if frame_probs and idx < len(frame_probs):
                                # Flag low confidence frames (prob near threshold)
                                frame_prob = frame_probs[idx]
                                if abs(frame_prob - default_threshold) < 0.1:
                                    caption += " ⚠"
                            st.image(crop_bgr, caption=caption, width=100)
                
                # Warnings
                if warnings_list:
                    st.markdown('<div class="warning-box">', unsafe_allow_html=True)
                    st.write("⚠️ **Warnings:**")
                    for w in warnings_list:
                        st.write(f"• {w}")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # ──────────────────────────────────────────────────
                # TEST LOG ENTRY (session only on HF Space)
                # ──────────────────────────────────────────────────
                st.write("### 📝 Save to Test Log (Session Only)")
                st.caption("On HF Space, logs are stored in a temporary file and cleared when the Space restarts.")
                col_log1, col_log2 = st.columns(2)
                with col_log1:
                    true_label = st.selectbox(
                        "True label (if known):",
                        ["unknown", "REAL", "FAKE"],
                        index=0,
                        key="true_label_selector"
                    )
                with col_log2:
                    source = st.selectbox(
                        "Source:",
                        ["webcam", "YouTube", "other"],
                        index=0,
                        key="source_selector"
                    )
                
                if st.button("💾 Save to Test Log"):
                    entry = {
                        "timestamp": datetime.datetime.now().isoformat(),
                        "filename": uploaded_file.name,
                        "true_label": true_label,
                        "predicted_label": default_label,
                        "fake_probability": prob if prob is not None else 0.0,
                        "verdict": default_label,
                        "model_version": model_version,
                        "threshold_used": round(selected_threshold, 3),
                        "source": source
                    }
                    save_test_log_entry(entry)
                    st.success("Saved to test log (session only)!")
                
            except Exception as e:
                # Log full traceback to terminal
                traceback.print_exc()
                # Show readable error in UI
                st.error(f"Inference failed: {type(e).__name__}: {e}")
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
    
    st.markdown('</div>', unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────
# TEST LOG TAB (Session Only)
# ──────────────────────────────────────────────────────────
with tab_log:
    st.markdown('<div class="tab-content">', unsafe_allow_html=True)
    
    st.info("📝 **Session-only log**: Entries are stored in a temporary file and will be lost when the Space restarts or goes to sleep.")
    
    log_df = load_test_log()
    metrics = compute_log_metrics(log_df)
    
    if len(log_df) == 0:
        st.caption("No test entries yet. Analyze a file and save the result.")
    else:
        # Metrics
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f'<div class="metric-card"><div class="metric-val">{metrics["accuracy"]:.2%}</div><div class="metric-lbl">Accuracy</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-card"><div class="metric-val">{metrics["balanced_accuracy"]:.2%}</div><div class="metric-lbl">Balanced Accuracy</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-card"><div class="metric-val">{metrics["total"]}</div><div class="metric-lbl">Total Entries</div></div>', unsafe_allow_html=True)
        
        st.caption(f"Known: {metrics.get('known', 0)} | REAL: {metrics['real_count']} | FAKE: {metrics['fake_count']}")
        
        # Export button
        csv_data = log_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Test Log (CSV)",
            data=csv_data,
            file_name="webcam_test_log.csv",
            mime="text/csv",
            width="stretch"
        )
        
        st.divider()
        
        # Show log entries
        st.write("### Log Entries")
        for _, row in log_df.iloc[::-1].iterrows():
            pred_label = row['predicted_label']
            entry_class = f"log-entry log-entry-{pred_label.lower()}"
            
            true_display = row['true_label'] if row['true_label'] != "unknown" else "?"
            true_color = "#8B949E" if row['true_label'] == "unknown" else (
                "#238636" if row['true_label'] == "REAL" else "#DA3633"
            )
            prob_val = row.get('fake_probability', 0.0)
            thresh_used = row.get('threshold_used', default_threshold)
            src = row.get('source', 'unknown')
            
            st.markdown(f"""
            <div class="{entry_class}">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
                    <div>
                        <b style="font-size: 0.85rem; color: #E6EDF3;">{row['filename']}</b>
                        <small style="color: #8B949E; margin-left: 8px;">{row['timestamp'][:19]}</small>
                    </div>
                    <div style="font-size: 0.75rem; color: #8B949E;">
                        Source: {src} | Thresh: {thresh_used:.3f}
                    </div>
                </div>
                <div style="color: {get_label_color(pred_label)}; font-size: 0.8rem; font-weight: 700; margin-top: 4px;">
                    Pred: {pred_label} ({prob_val:.2%}) | True: <span style="color:{true_color};">{true_display}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)