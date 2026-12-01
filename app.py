"""TruthLens unified Streamlit dashboard for multimodal authenticity analysis."""

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from config import (
    DEFAULT_NUM_FRAMES,
    DEVICE,
    RESNET18_MODEL_PATH,
    TEXT_MODEL_PATH,
    TEXT_VECTORIZER_PATH,
)
from detection.image_detector import ImageDetector
from detection.text_detector import TextDetector
from detection.video_detector import VideoDetector

MAX_VIDEO_MB = 50
MAX_VIDEO_BYTES = MAX_VIDEO_MB * 1024 * 1024

st.set_page_config(
    page_title="TruthLens | AI Authenticity & Deepfake Analyzer",
    page_icon="🔍",
    layout="wide",
)


def _inject_styles() -> None:
    """Apply clean dark-friendly minimalist styling for badges and chips."""
    st.markdown(
        """
        <style>
        .tl-badge {
            display: inline-block;
            padding: 0.3rem 0.85rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.9rem;
            margin-bottom: 0.5rem;
        }
        .tl-badge-reliable {
            background-color: rgba(34, 197, 94, 0.16);
            color: #4ade80;
            border: 1px solid rgba(74, 222, 128, 0.35);
        }
        .tl-badge-mixed {
            background-color: rgba(234, 179, 8, 0.16);
            color: #facc15;
            border: 1px solid rgba(250, 204, 21, 0.35);
        }
        .tl-badge-misleading {
            background-color: rgba(239, 68, 68, 0.16);
            color: #f87171;
            border: 1px solid rgba(248, 113, 113, 0.35);
        }
        .tl-chip {
            display: inline-block;
            padding: 0.25rem 0.65rem;
            margin: 0.2rem 0.35rem 0.2rem 0;
            border-radius: 0.5rem;
            background-color: rgba(239, 68, 68, 0.18);
            color: #fca5a5;
            border: 1px solid rgba(248, 113, 113, 0.4);
            font-family: monospace;
            font-size: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_badge(label: str) -> None:
    """Render a styled verdict badge."""
    lower = label.lower()
    if any(k in lower for k in ("reliable", "authentic")):
        cls = "tl-badge-reliable"
    elif "mixed" in lower or "unclear" in lower:
        cls = "tl-badge-mixed"
    else:
        cls = "tl-badge-misleading"
    st.markdown(f'<span class="tl-badge {cls}">{label}</span>', unsafe_allow_html=True)


@st.cache_resource
def load_text_detector() -> TextDetector | None:
    """Load and cache TextDetector if model artifacts exist."""
    if not TEXT_MODEL_PATH.exists() or not TEXT_VECTORIZER_PATH.exists():
        return None
    return TextDetector()


@st.cache_resource
def load_vision_detectors() -> tuple[ImageDetector | None, VideoDetector | None]:
    """Load and cache ImageDetector and VideoDetector if checkpoint exists."""
    if not RESNET18_MODEL_PATH.exists():
        return None, None
    image_detector = ImageDetector()
    video_detector = VideoDetector(image_detector)
    return image_detector, video_detector


def _render_text_tab(text_detector: TextDetector | None) -> None:
    """Render Tab 1: Text (Claim Analysis)."""
    st.subheader("Text Claim Analysis")
    st.info(
        "Note: This NLP model is trained on political statements from the **LIAR** dataset "
        "and evaluates linguistic patterns rather than performing live web fact-checking."
    )

    if text_detector is None:
        st.warning(
            f"Text model artifacts not found (`{TEXT_MODEL_PATH.name}` / `{TEXT_VECTORIZER_PATH.name}`). "
            "Run `python training/train_text_model.py` to train and enable text analysis."
        )
        return

    statement = st.text_area(
        "Paste a news claim, headline, or statement:",
        height=140,
        placeholder="e.g., Unemployment fell to its lowest level in 50 years last quarter.",
    )

    if st.button("Analyze Claim", type="primary", key="analyze_claim_btn"):
        if not statement.strip():
            st.warning("Please enter a claim or statement to analyze.")
            return

        with st.spinner("Analyzing linguistic patterns..."):
            result = text_detector.predict(statement)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.caption("Verdict Group")
            _render_badge(result["verdict_group"])
        with col2:
            st.metric("Predicted LIAR Class", result["label"])
        with col3:
            st.metric("Confidence", f"{result['confidence']:.2f}%")

        st.markdown("#### Class Probabilities")
        prob_df = pd.DataFrame(
            {
                "Class": list(result["probabilities"].keys()),
                "Probability (%)": [round(p * 100.0, 2) for p in result["probabilities"].values()],
            }
        ).set_index("Class")
        st.bar_chart(prob_df, horizontal=True)


def _render_image_tab(image_detector: ImageDetector | None) -> None:
    """Render Tab 2: Image (Deepfake Scan)."""
    st.subheader("Image Deepfake Scan")

    if image_detector is None:
        st.warning(
            f"Deepfake vision checkpoint not found (`{RESNET18_MODEL_PATH.name}`). "
            "Run `python training/train_resnet18.py` to train and enable image/video analysis."
        )
        return

    uploaded_image = st.file_uploader(
        "Upload a face image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        key="image_uploader",
    )

    if uploaded_image is None:
        return

    pil_img = Image.open(uploaded_image).convert("RGB")

    with st.spinner("Detecting face and running ResNet-18 scan..."):
        result = image_detector.predict(pil_img)

    if not result["face_detected"]:
        st.warning(
            "No face was detected by MTCNN. A center-cropped fallback frame was evaluated instead, "
            "which may reduce accuracy."
        )

    col_orig, col_crop = st.columns(2)
    with col_orig:
        st.image(pil_img, caption="Original Image", use_container_width=True)
    with col_crop:
        st.image(
            result["cropped_face"],
            caption="MTCNN Face Crop (224x224 Input)",
            use_container_width=True,
        )

    kpi1, kpi2, kpi3 = st.columns(3)
    with kpi1:
        st.caption("Verdict")
        _render_badge(result["label"])
    with kpi2:
        st.metric("Real Score", f"{result['real_score']:.2f}%")
    with kpi3:
        st.metric("Manipulated Score", f"{result['fake_score']:.2f}%")


def _render_video_tab(video_detector: VideoDetector | None) -> None:
    """Render Tab 3: Video (Frame Analysis)."""
    st.subheader("Video Frame Analysis")
    st.caption(f"Supported formats: MP4, MOV, AVI (maximum upload size: {MAX_VIDEO_MB} MB).")

    if video_detector is None:
        st.warning(
            f"Deepfake vision checkpoint not found (`{RESNET18_MODEL_PATH.name}`). "
            "Run `python training/train_resnet18.py` to train and enable image/video analysis."
        )
        return

    uploaded_video = st.file_uploader(
        "Upload a video file",
        type=["mp4", "mov", "avi"],
        key="video_uploader",
    )
    num_frames = st.slider(
        "Frames to sample",
        min_value=8,
        max_value=32,
        value=DEFAULT_NUM_FRAMES,
        step=1,
    )

    if uploaded_video is None:
        return

    if uploaded_video.size > MAX_VIDEO_BYTES:
        st.error(f"File exceeds the {MAX_VIDEO_MB} MB limit. Please upload a smaller clip.")
        return

    if not st.button("Analyze Video", type="primary", key="analyze_video_btn"):
        return

    suffix = Path(uploaded_video.name).suffix or ".mp4"
    tmp_path: Path | None = None
    try:
        progress = st.progress(10, text="Saving uploaded video to temporary file...")
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_video.read())
            tmp_path = Path(tmp_file.name)

        progress.progress(40, text=f"Sampling {num_frames} frames and running batched inference...")
        result = video_detector.predict(tmp_path, num_frames=num_frames)
        progress.progress(100, text="Analysis complete.")
    except Exception as exc:
        st.error(f"Video analysis failed: {exc}")
        return
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    # Top KPI cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.caption("Overall Verdict")
        _render_badge(result["verdict"])
    with k2:
        st.metric("Average Fake Score", f"{result['average_fake_score']:.2f}%")
    with k3:
        st.metric("Frames Analyzed", result["frames_analyzed"])
    with k4:
        st.metric("Suspicious Frames", result["suspicious_frame_count"])

    # Suspicious Timestamps chips
    st.markdown("#### Suspicious Timestamps")
    if result["suspicious_timestamps"]:
        chips_html = "".join(
            f'<span class="tl-chip">{ts}</span>' for ts in result["suspicious_timestamps"]
        )
        st.markdown(chips_html, unsafe_allow_html=True)
    else:
        st.success("No suspicious frames crossed the manipulation threshold.")

    # Line chart of Fake Probability (%) over timestamps
    st.markdown("#### Fake Probability Over Video Timestamps")
    breakdown_df = pd.DataFrame(result["frame_breakdown"])
    chart_df = breakdown_df[["timestamp", "fake_score"]].rename(
        columns={"timestamp": "Timestamp", "fake_score": "Fake Probability (%)"}
    )
    st.line_chart(chart_df.set_index("Timestamp"))

    # Expandable frame-by-frame table
    with st.expander("Frame-by-Frame Results"):
        st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

    # Download JSON Report
    report_payload = {
        "filename": uploaded_video.name,
        "verdict": result["verdict"],
        "average_fake_score": result["average_fake_score"],
        "majority_vote_ratio": result["majority_vote_ratio"],
        "frames_analyzed": result["frames_analyzed"],
        "suspicious_frame_count": result["suspicious_frame_count"],
        "suspicious_timestamps": result["suspicious_timestamps"],
        "metadata": result["metadata"],
        "frame_breakdown": result["frame_breakdown"],
    }
    st.download_button(
        label="Download JSON Report",
        data=json.dumps(report_payload, indent=2),
        file_name=f"{Path(uploaded_video.name).stem}_truthlens_report.json",
        mime="application/json",
    )


def main() -> None:
    """Render the TruthLens dashboard."""
    _inject_styles()

    st.title("🔍 TruthLens")
    st.caption(
        f"AI Authenticity & Deepfake Analyzer · Inference Device: `{DEVICE}`"
    )

    text_detector = load_text_detector()
    image_detector, video_detector = load_vision_detectors()

    tab_text, tab_image, tab_video = st.tabs(
        [
            "Text (Claim Analysis)",
            "Image (Deepfake Scan)",
            "Video (Frame Analysis)",
        ]
    )

    with tab_text:
        _render_text_tab(text_detector)

    with tab_image:
        _render_image_tab(image_detector)

    with tab_video:
        _render_video_tab(video_detector)

    st.divider()
    st.caption(
        "⚠️ Disclaimer: TruthLens outputs are probabilistic AI indicators for research and "
        "triage purposes, not absolute proof of authenticity or fabrication."
    )


if __name__ == "__main__":
    main()
