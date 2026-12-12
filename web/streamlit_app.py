"""Workplace Safety Monitor website.

Run from the project folder:
    streamlit run web/streamlit_app.py
"""

import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wsm.config import load_config  # noqa: E402
from wsm.pipeline import COLOURS_RGB, analyse_video  # noqa: E402

st.set_page_config(page_title="Workplace Safety Monitor", page_icon="🦺", layout="wide")
CONFIG = load_config()
ICONS = {"green": "🟢", "red": "🔴", "orange": "🟠"}


def clock(seconds):
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def spans_text(spans):
    return ", ".join(f"{clock(a)}–{clock(b)}" for a, b in spans) or "—"


@st.cache_resource(show_spinner="Loading the detector…")
def get_detector(weights_path):
    import torch

    from wsm.detector import load_model, make_detector

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(weights_path, device, CONFIG["detector"]["min_score"])
    return make_detector(model, device)


def timeline(workers, duration):
    """One row per worker: grey while seen, red when the helmet is missing, orange for the vest."""
    fig, ax = plt.subplots(figsize=(10, 0.6 + 0.5 * len(workers)))
    for row, worker in enumerate(workers):
        y = len(workers) - 1 - row
        start, end = worker["first_seen_s"], worker["last_seen_s"]
        ax.broken_barh([(start, max(end - start, 0.2))], (y - 0.3, 0.6), color="#d9dde3")
        ax.broken_barh([(a, max(b - a, 0.2)) for a, b in worker["helmet_missing"]], (y - 0.3, 0.3), color="#c0392b")
        ax.broken_barh([(a, max(b - a, 0.2)) for a, b in worker["vest_missing"]], (y, 0.3), color="#e67e22")
    ax.set_yticks(range(len(workers)))
    ax.set_yticklabels([f"ID {w['worker_id']}" for w in reversed(workers)])
    ax.set_xlim(0, max(duration, 1))
    ax.set_xlabel("time in video (s)  ·  red = no helmet, orange = no vest")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


st.title("🦺 Workplace Safety Monitor")
st.caption("Upload a construction-site video. Every worker is tracked and checked for a helmet and a vest over time. "
           "Results support a human safety inspector; they are not a safety guarantee.")

with st.sidebar:
    st.header("Settings")
    weights = st.text_input("Detector weights", "weights/detector.pt",
                            help="best.pt from training, copied into the weights folder")
    weights_path = (ROOT / weights) if not Path(weights).is_absolute() else Path(weights)
    if weights_path.exists():
        st.success("Detector found")
    else:
        st.error("Detector file not found. Train it with notebooks/01_train_detector.ipynb, "
                 "then copy detector.pt from your Drive into the weights folder.")
    with st.expander("Decision rules"):
        rules = CONFIG["decision"]
        st.markdown(
            f"- At least **{rules['min_visible_frames']}** clearly visible frames, otherwise 🟠\n"
            f"- Item seen in **≥ {rules['present_share']:.0%}** of visible frames = present\n"
            f"- Item seen in **≤ {rules['missing_share']:.0%}** = potentially missing\n"
            f"- Frames analysed: **{CONFIG['video']['sample_fps']} per second**"
        )

upload = st.file_uploader("Site video", type=["mp4", "mov", "avi", "mkv"])

if upload and st.button("Analyse video", type="primary", disabled=not weights_path.exists()):
    detect = get_detector(str(weights_path))
    work_dir = Path(tempfile.mkdtemp(prefix="wsm_"))
    video_path = work_dir / f"upload{Path(upload.name).suffix}"
    video_path.write_bytes(upload.getvalue())
    bar = st.progress(0.0, text="Analysing…")
    try:
        result = analyse_video(video_path, detect, CONFIG, output_path=work_dir / "annotated.mp4",
                               progress=lambda f: bar.progress(f, text=f"Analysing… {f:.0%}"))
    except ValueError as error:
        st.error(str(error))
        st.stop()
    finally:
        video_path.unlink(missing_ok=True)  # the uploaded video is not kept
    bar.empty()
    st.session_state["result"] = result
    st.session_state["video"] = (work_dir / "annotated.mp4").read_bytes()
    (work_dir / "annotated.mp4").unlink(missing_ok=True)
    work_dir.rmdir()

if "result" in st.session_state:
    result = st.session_state["result"]
    workers = result["workers"]
    counts = {colour: sum(1 for w in workers if w["colour"] == colour) for colour in COLOURS_RGB}

    cols = st.columns(4)
    cols[0].metric("Workers tracked", len(workers))
    cols[1].metric("🟢 Compliant", counts["green"])
    cols[2].metric("🔴 Potential violation", counts["red"])
    cols[3].metric("🟠 Verify manually", counts["orange"])

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Annotated video")
        st.video(st.session_state["video"])
        st.download_button("Download annotated video", st.session_state["video"], "annotated.mp4", "video/mp4")
    with right:
        st.subheader("Workers")
        st.dataframe(
            [{
                "Worker": f"{ICONS[w['colour']]} ID {w['worker_id']}",
                "Result": w["outcome"],
                "Seen": f"{clock(w['first_seen_s'])}–{clock(w['last_seen_s'])}",
                "No helmet": spans_text(w["helmet_missing"]),
                "No vest": spans_text(w["vest_missing"]),
                "Clear frames": w["visible_frames"],
            } for w in workers],
            hide_index=True,
        )

    if workers:
        st.subheader("Timeline")
        st.pyplot(timeline(workers, result["duration_s"]))
    else:
        st.info("No workers were detected in this video.")
