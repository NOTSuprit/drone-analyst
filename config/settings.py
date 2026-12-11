import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def setting(name: str, default=""):
    """Read environment settings locally or Streamlit Cloud secrets when deployed."""
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st
        return st.secrets.get(name, default)
    except Exception:
        return default


def get_db_path() -> str:
    return os.getenv("DB_PATH", "data/drone.db")


ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = Path(os.getenv("RUNS_DIR", ROOT / "data" / "runs"))
DEFAULTS = {
    "event_gap_s": 90,            # silence longer than this ends an event
    "track_max_gap_s": 120,       # a track survives this long without detections
    "telemetry_tolerance_s": 60,  # max distance when matching telemetry to a frame
    "alert_cooldown_s": 60,       # suppress duplicate zone alerts from fragmented tracks/events
    "battery_low_pct": 20, "battery_critical_pct": 10,
    "yolo_model": os.getenv("YOLO_MODEL", "yolov8n.pt"),
    "yolo_conf": 0.35,
    "vlm_max_gap_s": 30,          # force a VLM refresh at least this often
    "max_vlm_calls": int(os.getenv("MAX_VLM_CALLS", "25")),
    "max_frames": int(os.getenv("MAX_FRAMES", "60")),
    "max_upload_mb": int(os.getenv("MAX_UPLOAD_MB", "50")),
}


def resolve_path(p):
    """Image paths are stored relative to the project root when possible."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def store_path(p):
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)
