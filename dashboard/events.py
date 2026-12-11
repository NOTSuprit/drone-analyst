import pandas as pd
import streamlit as st
from dashboard.common import banner, empty_state, page_header, section_header, thumb_grid
from ingestion.timeutil import fmt_hm, fmt_hms
from storage import store, zones as zs


def render(conn):
    page_header("SECURITY EVENTS", "Event timeline", "Continuous entity presence grouped across sampled frames and zones.")
    banner(conn)
    c1, c2, c3 = st.columns([2, 1, 1])
    text = c1.text_input("Search (label, track id, text)", placeholder="e.g. Ford, person-3, Garage")
    cls = c2.selectbox("Object", ["all", "person", "car", "truck", "motorcycle", "bus", "vehicle"])
    zone = c3.selectbox("Zone", ["all"] + [z.name for z in zs.list_zones(conn)])
    evs = store.list_events(conn, None if cls == "all" else cls, None if zone == "all" else zone, text or None)
    section_header("Detected events", "One event represents one continuous presence of one entity.", f"{len(evs)} EVENTS")
    if not evs:
        empty_state("No events match", "Try widening the filters, or analyze a video to create the event timeline.", "◇")
        return
    df = pd.DataFrame([{"Log": f"{e['label']} spotted at {e['zone_name'] or 'monitored area'}, {fmt_hm(e['start_ts'])}.",
                        "Start": fmt_hms(e["start_ts"]), "End": fmt_hms(e["end_ts"]), "Entity": e["track_id"],
                        "Zone": e["zone_name"] or "-", "Frames": len(e["frame_ids"])} for e in evs])
    st.dataframe(df, width="stretch", hide_index=True)
    pick = st.selectbox("Inspect event frames", range(len(evs)), format_func=lambda i: df.iloc[i]["Log"])
    frames = [store.get_frame(conn, f) for f in evs[pick]["frame_ids"][:8]]
    thumb_grid(conn, [f for f in frames if f])
