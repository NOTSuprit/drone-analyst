import uuid
from datetime import datetime, time
from pathlib import Path
import cv2
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates
from agent.graph import LiveAIUnavailable, live_ready, run_pipeline
from config.settings import DEFAULTS, RUNS_DIR, resolve_path
from dashboard.common import banner, page_header, section_header, thumb_grid, workflow_stepper
from dashboard.zones import rule_fields
from ingestion.telemetry import load_telemetry_csv
from ingestion.timeutil import from_dt
from ingestion.video import video_metadata
from schemas.models import Zone, ZoneRule
from storage import store, zones as zs
from vision.geometry import px_to_norm
from vision.render import draw_pending, overlay

def _progress():
    bar, txt = st.progress(0.0), st.empty()
    return lambda f, m: (bar.progress(f), txt.caption(m))


def render(conn):
    has_result = bool(store.stats(conn)["frames"])
    has_upload = bool(st.session_state.get("upload_preview"))
    page_header("LIVE ANALYSIS", "Analyze video", "A guided workflow from raw aerial footage to actionable security intelligence.")
    workflow_stepper(["Upload video", "Configure zones", "Configure rules", "Analyze", "View results"],
                     5 if has_result else 2 if has_upload else 1, 5 if has_result else 1 if has_upload else 0)
    banner(conn)
    _live(conn)
    s = store.stats(conn)
    if s["frames"]:
        st.divider()
        section_header("Processed frames", "A visual sample from the latest analysis.", f"{s['frames']} FRAMES")
        run = store.get_meta(conn, "run", {})
        st.caption(f"{run.get('frames_extracted')} frames sampled every {run.get('interval_used_s')} s; VLM called on {run.get('vlm_calls')} of them "
                   f"(frames marked [YOLO only] were not sent to the vision model, to control cost).")
        thumb_grid(conn, store.query_frames(conn, limit=12), cols=4)


def _live(conn):
    section_header("Video input", "Upload an MP4 to begin. Optional telemetry can be attached before analysis.", "MP4 / MOV / AVI / MKV")
    ok, missing = live_ready()
    if not ok:
        st.error("LIVE_AI is not available. Missing: " + ", ".join(missing) +
                 ". Install the project requirements and set OPENAI_API_KEY before analyzing a video.")
        st.code("pip install -r requirements.txt\nexport OPENAI_API_KEY=your-key", language="bash")
    up = st.file_uploader(f"Upload MP4 (max {DEFAULTS['max_upload_mb']} MB)", type=["mp4", "mov", "avi", "mkv"])
    if not up:
        return
    if up.size > DEFAULTS["max_upload_mb"] * 1024 * 1024:
        st.error("File too large for this deployment."); return
    path = RUNS_DIR / "uploads" / f"{uuid.uuid4().hex[:8]}_{Path(up.name).name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(up.getvalue())
    try:
        meta = video_metadata(path)
    except ValueError as e:
        st.error(f"Could not read this video: {e}"); return
    st.markdown(f'<div class="source-bar"><span class="source-dot"></span><span><b>Video ready</b> · {meta["width"]}×{meta["height"]} · '
                f'{meta["fps"]:.1f} fps · {meta["duration_s"]:.1f} s · {meta["frame_count"]} source frames</span></div>', unsafe_allow_html=True)
    cap = cv2.VideoCapture(str(path)); okf, first = cap.read(); cap.release()
    if okf:
        pv = RUNS_DIR / "uploads" / (path.stem + "_first.jpg"); cv2.imwrite(str(pv), first)
        st.session_state["upload_preview"] = str(pv)
        st.image(cv2.cvtColor(first, cv2.COLOR_BGR2RGB), caption="First frame — draw optional restricted zones below",
                 width=min(meta["width"], 820))
        _pre_analysis_zones(conn, str(pv))
    a, b, c = st.columns(3)
    interval = a.slider("Sample every (s)", 0.5, 30.0, 2.0, 0.5)
    maxf = b.slider("Max frames", 5, DEFAULTS["max_frames"], min(30, DEFAULTS["max_frames"]))
    maxv = c.slider("Max GPT-4o calls", 1, DEFAULTS["max_vlm_calls"], min(10, DEFAULTS["max_vlm_calls"]))
    d, t = st.columns(2)
    start = from_dt(datetime.combine(d.date_input("Video start date", datetime(2026, 12, 8)), t.time_input("Video start time", time(23, 55))))
    csvf = st.file_uploader("Optional telemetry CSV (t_seconds, lat, lon, altitude_m, speed_mps, battery_pct, heading_deg[, drone_zone])", type=["csv"])
    st.caption("Zones are optional. With no zones, the analysis still tracks objects and activity but produces no zone-entry alerts. "
               "Without a CSV, fallback telemetry is generated for the video.")
    if st.button("Analyze video", type="primary"):
        if not ok:
            return
        try:
            tel = load_telemetry_csv(csvf.getvalue(), start) if csvf else None
            run_pipeline(conn, video_path=str(path), interval_s=interval, max_frames=maxf, video_start_ts=start,
                         telemetry=tel, cfg={"max_vlm_calls": maxv}, progress=_progress())
            st.session_state.pop("chat", None); st.rerun()
        except (LiveAIUnavailable, ImportError, ValueError, OSError) as e:
            st.error(str(e))


def _pre_analysis_zones(conn, preview_path: str):
    """Draw and persist optional zone/rule configuration before analysis."""
    section_header("Restricted zones", "Define the areas that should generate zone-aware security events.", "OPTIONAL")
    st.caption("Click at least three points to draw a polygon. Each saved zone and its rules are stored in SQLite and reused by analysis.")
    zones = zs.list_zones(conn)
    if not zones:
        st.info("No zones configured. The run will perform general object/activity monitoring without zone-entry alerts.")
    else:
        st.success(f"{len(zones)} saved zone(s) will be used for this analysis.")
        for zone in zones:
            st.caption(f"• {zone.name} — {len(zs.list_rules(conn, zone.id))} rule(s)")

    img = cv2.imread(str(resolve_path(preview_path)))
    if img is None:
        st.warning("The first-frame preview is unavailable; configure zones later from Zones & Rules.")
        return
    h, w = img.shape[:2]
    pending = st.session_state.setdefault("pre_analysis_pending_pts", [])
    shown = draw_pending(overlay(img, zones), [(x * w, y * h) for x, y in pending])
    click = streamlit_image_coordinates(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), width=min(w, 820), key="pre_analysis_zone_canvas")
    if click:
        cid = (click.get("unix_time"), click["x"], click["y"])
        if st.session_state.get("pre_analysis_last_click") != cid:
            st.session_state["pre_analysis_last_click"] = cid
            pending.append(px_to_norm(click["x"], click["y"], click["width"], click["height"]))
            st.rerun()
    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("Undo point", disabled=not pending, key="pre_analysis_undo"):
        pending.pop(); st.rerun()
    if b2.button("Clear points", disabled=not pending, key="pre_analysis_clear"):
        pending.clear(); st.rerun()
    st.write(f"Pending polygon: **{len(pending)}** point(s)" + ("" if len(pending) >= 3 else " (need at least 3)"))
    if len(pending) < 3:
        return
    with st.form("pre_analysis_new_zone"):
        name = st.text_input("Zone name", key="pre_analysis_zone_name")
        add_rule = st.checkbox("Configure a security rule", True, key="pre_analysis_add_rule")
        vals = rule_fields("pre_analysis_rule") if add_rule else None
        if st.form_submit_button("Save zone configuration", type="primary"):
            try:
                zone = zs.create_zone(conn, Zone(name=name, polygon=list(pending), ref_width=w, ref_height=h))
                if vals:
                    zs.add_rule(conn, zone.id, ZoneRule(**vals))
                pending.clear()
                st.success(f"Saved {zone.name} and its security configuration.")
                st.rerun()
            except ValueError as e:
                st.error(str(e))
