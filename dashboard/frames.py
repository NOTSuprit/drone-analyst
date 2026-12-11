import streamlit as st
from dashboard.common import banner, empty_state, page_header, section_header, frame_image, thumb_grid
from ingestion.timeutil import fmt_full, fmt_hms
from storage import store, vector, zones as zs


def render(conn):
    page_header("EVIDENCE", "Frame explorer", "Search, compare and inspect the visual evidence behind detections and events.")
    banner(conn)
    c = st.columns([1, 1, 1, 1])
    cls = c[0].selectbox("Object", ["any", "person", "car", "truck", "motorcycle", "bus", "vehicle"])
    zone = c[1].selectbox("Zone", ["any"] + [z.name for z in zs.list_zones(conn)])
    t0 = c[2].text_input("From (HH:MM)", "00:00")
    t1 = c[3].text_input("To (HH:MM)", "23:59")
    q = st.text_input("Text / semantic search", placeholder="e.g. blue truck near the garage, person standing at the gate")
    sem = st.checkbox("Use semantic index (ChromaDB)", value=vector.available(), disabled=not vector.available())
    if q and sem:
        ids = vector.search(store.namespace(conn), q, 24)
        frames = [f for f in (store.get_frame(conn, i) for i in ids) if f]
        st.caption("Ranked by ChromaDB similarity (local hashed embeddings unless EMBEDDING_PROVIDER=openai).")
    else:
        frames = store.query_frames(conn, None if cls == "any" else cls, None if zone == "any" else zone,
                                    tod_from=t0 if (t0, t1) != ("00:00", "23:59") else None, tod_to=t1 if (t0, t1) != ("00:00", "23:59") else None,
                                    text=q or None, limit=500)
    section_header("Visual evidence", "Every sampled frame remains available, including YOLO-only observations.", f"{len(frames)} FRAMES")
    if not frames:
        empty_state("No frames match", "Adjust the filters or analyze an MP4 to populate the evidence gallery.", "▧")
        return
    thumb_grid(conn, frames[:16])
    f = frames[st.selectbox("Open frame", range(len(frames)), format_func=lambda i: f"{fmt_hms(frames[i]['ts'])}  {frames[i]['frame_id']}")]
    left, right = st.columns([3, 2])
    with left:
        img = frame_image(conn, f, st.toggle("Show zones and boxes", True))
        if img is not None:
            st.image(img)
    with right:
        section_header("Frame details", "Detection source, tracks and correlated telemetry.")
        st.markdown(f"**{f['frame_id']}** - {fmt_full(f['ts'])}")
        st.write(f["description"])
        source = "YOLO + OpenAI vision" if f["source"] == "yolo+vlm" else "YOLO detections only"
        st.caption(f"Source: {source}   Event id: {f['event_id']}")
        st.dataframe([{"class": o["object_class"], "track": o["track_id"], "zones": ", ".join(o["zone_names"]) or "-",
                       "conf": o["confidence"], **{k: v for k, v in o["attributes"].items()}} for o in f["objects"]], hide_index=True)
        tel = store.frame_telemetry(conn, f)
        telemetry_source = store.get_meta(conn, "run", {}).get("telemetry_source")
        st.markdown("**Correlated telemetry**" + (f" ({telemetry_source})" if telemetry_source else ""))
        st.json(tel) if tel else st.caption("No telemetry within tolerance of this frame.")
