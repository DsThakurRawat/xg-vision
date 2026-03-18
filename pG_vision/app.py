"""
pG Vision — Streamlit Web UI
===============================
Futuristic Manchester United Red/Black themed web application
for showcasing the Posterior Goals Vision pipeline.

Run: streamlit run pG_vision/app.py

Author: Rishabh Vats
"""

import streamlit as st
import cv2
import tempfile
import os
import time
import numpy as np
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# PAGE CONFIG & THEME
# =============================================================================
st.set_page_config(
    page_title="pG Vision — Posterior Goals",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Manchester United Red/Black Futuristic Theme
st.markdown("""
<style>
    /* === GLOBAL DARK THEME === */
    .stApp {
        background: linear-gradient(135deg, #0a0a0a 0%, #1a0000 50%, #0a0a0a 100%);
        color: #e0e0e0;
    }
    
    /* === SIDEBAR === */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a1a 0%, #2d0000 100%);
        border-right: 2px solid #c70000;
    }
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #ff2020 !important;
    }
    
    /* === HEADER === */
    .main-header {
        background: linear-gradient(90deg, #c70000 0%, #8b0000 50%, #1a0000 100%);
        padding: 20px 30px;
        border-radius: 12px;
        margin-bottom: 24px;
        border: 1px solid #ff3030;
        box-shadow: 0 0 30px rgba(199, 0, 0, 0.3);
    }
    .main-header h1 {
        color: #ffffff !important;
        font-family: 'Segoe UI', sans-serif;
        font-weight: 700;
        margin: 0;
        text-shadow: 0 0 20px rgba(255, 50, 50, 0.5);
    }
    .main-header p {
        color: #ffcccc;
        margin: 5px 0 0 0;
        font-size: 14px;
    }
    
    /* === METRIC CARDS === */
    .metric-card {
        background: linear-gradient(135deg, #1a1a1a, #2d0000);
        border: 1px solid #3d0000;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.5);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(199, 0, 0, 0.3);
    }
    .metric-value {
        color: #ff2020;
        font-size: 28px;
        font-weight: 700;
        font-family: 'Courier New', monospace;
    }
    .metric-label {
        color: #999;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* === TACTICAL BAR === */
    .tactical-bar {
        background: #1a1a1a;
        border: 1px solid #3d0000;
        border-radius: 8px;
        padding: 12px;
        margin-top: 8px;
    }
    .tac-label {
        color: #aaa;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .tac-value {
        color: #ff4040;
        font-size: 20px;
        font-weight: 700;
    }
    
    /* === PROGRESS BAR === */
    .progress-outer {
        background: #2a2a2a;
        border-radius: 6px;
        height: 10px;
        overflow: hidden;
        margin-top: 4px;
    }
    .progress-inner {
        height: 100%;
        border-radius: 6px;
        transition: width 0.5s ease;
    }
    .progress-red { background: linear-gradient(90deg, #8b0000, #ff2020); }
    .progress-orange { background: linear-gradient(90deg, #cc5500, #ff8800); }
    .progress-teal { background: linear-gradient(90deg, #006655, #00cc99); }
    
    /* === BUTTONS === */
    .stButton > button {
        background: linear-gradient(90deg, #c70000, #8b0000);
        color: white;
        border: 1px solid #ff3030;
        border-radius: 8px;
        font-weight: 600;
        padding: 8px 24px;
        transition: all 0.3s;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #ff2020, #c70000);
        box-shadow: 0 0 15px rgba(255, 32, 32, 0.4);
        transform: translateY(-1px);
    }
    
    /* === FILE UPLOADER === */
    [data-testid="stFileUploader"] {
        border: 2px dashed #3d0000;
        border-radius: 10px;
        padding: 10px;
    }
    
    /* === SELECT BOXES === */
    .stSelectbox > div > div {
        background: #1a1a1a;
        border: 1px solid #3d0000;
    }
    
    /* === HIDE STREAMLIT BRANDING === */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* === STATUS TEXT === */
    .status-text {
        color: #666;
        font-size: 12px;
        font-style: italic;
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# HEADER
# =============================================================================
st.markdown("""
<div class="main-header">
    <h1>⚽ pG Vision — Posterior Goals</h1>
    <p>Next-gen football analytics powered by RT-DETR Transformers & Graph Neural Networks</p>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# SIDEBAR — CONTROLS
# =============================================================================
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    
    model_choice = st.selectbox(
        "Detection Engine",
        options=["rtdetr", "yolo"],
        format_func=lambda x: "🔬 RT-DETR (Transformer)" if x == "rtdetr" else "🏎️ YOLOv8 (CNN)",
        index=0,
    )
    
    show_tactics = st.toggle("📊 GNN Tactical Analysis", value=True)
    
    frame_skip = st.slider("Frame Skip Interval", min_value=1, max_value=5, value=2,
                           help="1 = every frame (slow), 2 = every other frame (balanced)")
    
    max_frames = st.number_input("Max Frames (0 = all)", min_value=0, value=0, step=50)
    
    st.markdown("---")
    st.markdown("## 🏟️ Team Colors")
    
    home_color = st.color_picker("Home Team (BGR)", value="#00FFFF")
    away_color = st.color_picker("Away Team (BGR)", value="#FF0000")
    
    st.markdown("---")
    st.markdown("## 📈 Live Metrics")
    
    # Placeholders for live metrics
    metrics_placeholder = st.empty()
    tactical_placeholder = st.empty()
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #555; font-size: 11px;">
        <strong>pG Vision v2.0</strong><br>
        RT-DETR • GNN • CUDA<br>
        Built by Rishabh Vats
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# MAIN CONTENT — VIDEO UPLOAD & PROCESSING
# =============================================================================

col1, col2 = st.columns([2, 1])

with col1:
    uploaded_file = st.file_uploader(
        "Upload a football match video",
        type=["mp4", "avi", "mov", "mkv"],
        help="Drag and drop a broadcast football video to analyze"
    )

with col2:
    if uploaded_file:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">UPLOADED</div>
            <div class="metric-value" style="font-size: 16px;">📹 {uploaded_file.name}</div>
            <div class="status-text">{uploaded_file.size / (1024*1024):.1f} MB</div>
        </div>
        """, unsafe_allow_html=True)

# Process button
if uploaded_file:
    process_btn = st.button("🚀 Run pG Vision Analysis", use_container_width=True)
    
    if process_btn:
        # Save uploaded file to temp
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_in:
            tmp_in.write(uploaded_file.read())
            input_path = tmp_in.name
        
        output_path = tempfile.mktemp(suffix="_pg_output.mp4")
        
        # Initialize processor
        with st.spinner(f"Loading {model_choice.upper()} model..."):
            try:
                from pG_vision.processor import PGVideoProcessor
                processor = PGVideoProcessor(model_type=model_choice)
                processor.frame_skip_interval = frame_skip
                
                if show_tactics:
                    processor.init_gnn()
            except Exception as e:
                st.error(f"Failed to initialize processor: {e}")
                st.stop()
        
        # Process video
        cap, out, w, h = processor.load_video(input_path, output_path,
                                               max_frames=max_frames if max_frames > 0 else None)
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames > 0:
            total_frames = min(total_frames, max_frames)
        
        progress_bar = st.progress(0, text="Initializing pipeline...")
        frame_display = st.empty()
        stats_row = st.columns(4)
        
        frame_idx = 0
        start_time = time.time()
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            try:
                if frame_idx % processor.frame_skip_interval == 0:
                    if model_choice == "rtdetr":
                        detections = processor.detector.detect_and_track(frame)
                    else:
                        detections = processor.detector.detect_and_track_advanced(frame)
                    
                    drawn = processor.draw_overlay(frame, detections, show_tactics=show_tactics)
                    processor.last_drawn_frame = drawn
                else:
                    drawn = processor.last_drawn_frame if processor.last_drawn_frame is not None else frame
                
                out.write(drawn)
                
                # Update UI every 10 frames
                if frame_idx % 10 == 0:
                    elapsed = time.time() - start_time
                    fps = frame_idx / elapsed if elapsed > 0 else 0
                    pct = min(1.0, frame_idx / total_frames)
                    
                    progress_bar.progress(pct, text=f"Frame {frame_idx}/{total_frames} | {fps:.1f} FPS")
                    
                    # Show frame preview (downscaled)
                    preview = cv2.resize(drawn, (640, 360))
                    preview_rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                    frame_display.image(preview_rgb, use_container_width=True)
                    
                    # Update sidebar metrics
                    with metrics_placeholder.container():
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-label">HOME xG / pG</div>
                            <div class="metric-value">{processor.cumulative_xg['home']:.2f} / {processor.cumulative_vision_xg['home']:.2f}</div>
                        </div>
                        <br>
                        <div class="metric-card">
                            <div class="metric-label">AWAY xG / pG</div>
                            <div class="metric-value">{processor.cumulative_xg['away']:.2f} / {processor.cumulative_vision_xg['away']:.2f}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Update tactical scores
                    if show_tactics and processor.gnn_engine:
                        scores = processor._gnn_scores
                        with tactical_placeholder.container():
                            ds = scores.get('defensive_shape', 0)
                            pr = scores.get('pressing', 0)
                            pl = scores.get('passing_lanes', 0)
                            st.markdown(f"""
                            <div class="tactical-bar">
                                <div class="tac-label">Defensive Shape</div>
                                <div class="tac-value">{ds:.0f}</div>
                                <div class="progress-outer"><div class="progress-inner progress-red" style="width: {ds}%"></div></div>
                            </div>
                            <div class="tactical-bar">
                                <div class="tac-label">Pressing Intensity</div>
                                <div class="tac-value">{pr:.0f}</div>
                                <div class="progress-outer"><div class="progress-inner progress-orange" style="width: {pr}%"></div></div>
                            </div>
                            <div class="tactical-bar">
                                <div class="tac-label">Passing Lanes</div>
                                <div class="tac-value">{pl:.0f}</div>
                                <div class="progress-outer"><div class="progress-inner progress-teal" style="width: {pl}%"></div></div>
                            </div>
                            """, unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"Error on frame {frame_idx}: {e}")
                break
            
            frame_idx += 1
            if max_frames > 0 and frame_idx >= max_frames:
                break
        
        cap.release()
        out.release()
        
        elapsed_total = time.time() - start_time
        progress_bar.progress(1.0, text=f"✅ Completed! {frame_idx} frames in {elapsed_total:.1f}s")
        
        # Final stats
        st.markdown("---")
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.metric("Frames Processed", frame_idx)
        with col_b:
            st.metric("Avg FPS", f"{frame_idx / elapsed_total:.1f}")
        with col_c:
            st.metric("Model", model_choice.upper())
        with col_d:
            st.metric("GPU", "CUDA ✅" if processor.use_gpu else "CPU")
        
        # Download button
        if os.path.exists(output_path):
            with open(output_path, "rb") as f:
                st.download_button(
                    "📥 Download Processed Video",
                    data=f,
                    file_name=f"pG_vision_{uploaded_file.name}",
                    mime="video/mp4",
                    use_container_width=True,
                )
        
        # Cleanup temp files
        try:
            os.unlink(input_path)
        except:
            pass

else:
    # Empty state
    st.markdown("""
    <div style="text-align: center; padding: 80px 20px; color: #555;">
        <h2 style="color: #ff2020;">Upload a Match Video</h2>
        <p>Drag and drop an MP4 file above to start the Posterior Goals analysis.</p>
        <p style="font-size: 13px; color: #444;">
            Supports: MP4, AVI, MOV, MKV • GPU accelerated on NVIDIA GPUs
        </p>
    </div>
    """, unsafe_allow_html=True)
