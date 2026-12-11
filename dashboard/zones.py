import cv2
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates
from config.settings import resolve_path
from dashboard.common import banner, page_header, section_header
from ingestion.timeutil import fmt_hms
from schemas.models import Schedule, Zone, ZoneRule
from storage import store, zones as zs
from vision.geometry import px_to_norm
from vision.render import draw_pending, overlay

CLASSES = ["person", "car", "truck", "motorcycle", "bus", "bicycle"]
TYPES = {"loitering": "Loitering (dwell time)", "restricted_entry": "Restricted entry", "repeat_entry": "Repeat entry",
         "activity_in_schedule": "Unexpected activity"}


def rule_fields(key: str, r: ZoneRule | None = None) -> dict:
    r = r or ZoneRule(rule_type="restricted_entry", object_classes=["person"])
    c1, c2 = st.columns(2)
    rt = c1.selectbox("Rule type", list(TYPES), index=list(TYPES).index(r.rule_type), format_func=TYPES.get, key=f"{key}rt")
    cls = c2.multiselect("Applies to", CLASSES, default=r.object_classes, key=f"{key}cl")
    c3, c4, c5 = st.columns(3)
    dwell = c3.number_input("Loiter dwell (s)", 10, 7200, r.dwell_seconds or 180, 10, key=f"{key}dw", disabled=rt != "loitering")
    mx = c4.number_input("Max entries/day", 1, 50, r.max_entries or 1, key=f"{key}mx", disabled=rt != "repeat_entry")
    sev = c5.selectbox("Severity", ["low", "medium", "high", "critical"], index=["low", "medium", "high", "critical"].index(r.severity), key=f"{key}sv")
    always = st.checkbox("Always active", r.schedule.start is None, key=f"{key}al")
    s1, s2 = st.columns(2)
    start = s1.text_input("Active from (HH:MM)", r.schedule.start or "22:00", key=f"{key}s1", disabled=always)
    end = s2.text_input("Active until (HH:MM, may wrap past midnight)", r.schedule.end or "05:00", key=f"{key}s2", disabled=always)
    en = st.checkbox("Enabled", r.enabled, key=f"{key}en")
    return {"rule_type": rt, "object_classes": cls, "dwell_seconds": int(dwell) if rt == "loitering" else None,
            "max_entries": int(mx) if rt == "repeat_entry" else None,
            "schedule": Schedule() if always else Schedule(start=start, end=end), "severity": sev, "enabled": en}


def _reanalyze(conn):
    store.analyze(conn)
    st.rerun()


def render(conn):
    page_header("ZONE CONTROL", "Restricted areas", "Create, tune and maintain the polygons and rules that shape alert generation.")
    banner(conn)
    st.caption("Click points on a frame to outline a zone. Polygons are saved in normalized 0–1 coordinates, so they remain aligned when footage is resized. Zones are optional.")
    zones = zs.list_zones(conn)
    frames = store.query_frames(conn, limit=1000)
    sources = {}
    if st.session_state.get("upload_preview"):
        sources["Uploaded video - first frame"] = st.session_state["upload_preview"]
    for f in frames[:: max(1, len(frames) // 40)]:
        sources[f"{fmt_hms(f['ts'])} - {f['frame_id']}"] = f["image_path"]
    if not sources:
        st.info("Analyze a video first from Video Analysis to get a reference frame."); return
    ref = st.selectbox("Reference frame", list(sources))
    img = cv2.imread(str(resolve_path(sources[ref])))
    if img is None:
        st.error("Reference image not found."); return
    pend = st.session_state.setdefault("pending_pts", [])         # normalised points
    h, w = img.shape[:2]
    shown = overlay(img, zones)
    shown = draw_pending(shown, [(x * w, y * h) for x, y in pend])
    click = streamlit_image_coordinates(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), width=min(w, 820), key="zone_canvas")
    if click:
        cid = (click.get("unix_time"), click["x"], click["y"])
        if st.session_state.get("last_click") != cid:
            st.session_state["last_click"] = cid
            pend.append(px_to_norm(click["x"], click["y"], click["width"], click["height"]))   # normalise by DISPLAYED size
            st.rerun()
    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("Undo point", disabled=not pend):
        pend.pop(); st.rerun()
    if b2.button("Clear", disabled=not pend):
        pend.clear(); st.rerun()
    st.write(f"Pending polygon: **{len(pend)}** point(s)" + ("" if len(pend) >= 3 else " (need at least 3)"))
    if len(pend) >= 3:
        with st.form("newzone"):
            name = st.text_input("Zone name")
            add_rule = st.checkbox("Add a rule to this zone", True)
            with st.expander("Rule", expanded=True):
                vals = rule_fields("new")
            if st.form_submit_button("Save zone", type="primary"):
                try:
                    z = zs.create_zone(conn, Zone(name=name, polygon=list(pend), ref_width=w, ref_height=h))
                    if add_rule:
                        zs.add_rule(conn, z.id, ZoneRule(**vals))
                    pend.clear(); _reanalyze(conn)
                except ValueError as e:
                    st.error(str(e))
    st.divider()
    section_header("Saved configurations", "These zones and rules are persisted in SQLite and reused by analysis.", f"{len(zones)} ZONE(S)")
    if not zones:
        st.info("No zones configured. Analysis still works; add zones above or via Agent Chat.")
    for z in zones:
        with st.expander(f"{z.name}  ({len(zs.list_rules(conn, z.id))} rule(s))"):
            n = st.text_input("Name", z.name, key=f"zn{z.id}")
            a, b, c = st.columns(3)
            if a.button("Rename", key=f"rn{z.id}"):
                try:
                    zs.update_zone(conn, z.id, name=n); _reanalyze(conn)
                except ValueError as e:
                    st.error(str(e))
            if b.button("Replace polygon with pending drawing", key=f"rp{z.id}", disabled=len(pend) < 3):
                try:
                    zs.update_zone(conn, z.id, polygon=list(pend)); pend.clear(); _reanalyze(conn)
                except ValueError as e:
                    st.error(str(e))
            if c.button("Delete zone", key=f"dz{z.id}"):
                zs.delete_zone(conn, z.id); _reanalyze(conn)
            for r in zs.list_rules(conn, z.id):
                with st.form(f"rule{r.id}"):
                    st.markdown(f"**Rule #{r.id}**")
                    vals = rule_fields(f"r{r.id}", r)
                    s, d = st.columns(2)
                    if s.form_submit_button("Save rule"):
                        try:
                            zs.update_rule(conn, r.id, ZoneRule(**vals)); _reanalyze(conn)
                        except ValueError as e:
                            st.error(str(e))
                    if d.form_submit_button("Delete rule"):
                        zs.delete_rule(conn, r.id); _reanalyze(conn)
            with st.form(f"addrule{z.id}"):
                st.markdown("**Add rule**")
                vals = rule_fields(f"a{z.id}")
                if st.form_submit_button("Add rule"):
                    try:
                        zs.add_rule(conn, z.id, ZoneRule(**vals)); _reanalyze(conn)
                    except ValueError as e:
                        st.error(str(e))
