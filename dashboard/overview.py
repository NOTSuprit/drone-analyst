import pandas as pd
import streamlit as st
from dashboard.common import badge, banner, empty_state, metric_card, page_header, section_header
from ingestion.timeutil import fmt_full, fmt_hms
from storage import store, vector


def render(conn):
    page_header("COMMAND CENTER", "Analysis overview", "A live operational snapshot of the latest video analysis and security posture.")
    banner(conn)
    s = store.stats(conn)
    c = st.columns(5, gap="medium")
    for col, (k, v) in zip(c, [("Frames processed", s["frames"]), ("Events", s["events"]), ("Alerts", s["alerts"]),
                               ("Zones", s["zones"]), ("Telemetry samples", s["telemetry"])]):
        with col:
            metric_card(k, v, "SQLite source of truth")
    summ = store.get_meta(conn, "summary")
    if summ:
        section_header("Analysis summary", "Derived from the stored events and alerts.", "CONSISTENT")
        st.markdown(f'<div class="panel"><div style="font-size:1rem;line-height:1.65;color:#dce8f4">{summ["text"]}</div>'
                    f'<div class="muted" style="margin-top:.65rem">Deterministic summary · SQLite-backed</div></div>', unsafe_allow_html=True)
    if not s["frames"]:
        empty_state("No analysis data yet", "Upload an MP4 from Video Analysis to populate frames, events, alerts and agent chat.", "◈")
        return
    st.markdown(f'<div class="muted" style="margin:.8rem 0 1rem">Footage window · {fmt_full(s["first_ts"])} — {fmt_full(s["last_ts"])}</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        section_header("Recent alerts", "Latest security signals from the current analysis.", f"{s['alerts']} TOTAL")
        for a in store.list_alerts(conn)[-5:][::-1]:
            color = {"low":"#3B82F6","medium":"#F59E0B","high":"#F97316","critical":"#FB7185"}.get(a["severity"], "#64748B")
            st.markdown(f'<div class="card" style="--c:{color}"><div class="alert-row"><span class="alert-dot"></span><div>{badge(a["severity"])} '
                        f'<span class="muted" style="margin-left:.4rem">{fmt_hms(a["ts"])}</span><br><span style="display:block;margin-top:.35rem">{a["description"]}</span></div></div></div>', unsafe_allow_html=True)
        if not s["alerts"]:
            empty_state("No alerts raised", "The current analysis has no matching security alerts.", "✓")
    with right:
        section_header("Object analytics", "Tracked entities and event volume by class.")
        objects = pd.DataFrame(store.object_summary(conn)).rename(columns={"object_class": "class", "entities": "distinct entities"})
        if objects.empty:
            empty_state("No object events", "No tracked entities were persisted for this analysis.", "○")
        else:
            st.dataframe(objects[["class", "distinct entities", "events", "labels"]], width="stretch", hide_index=True)
        tel = store.load_telemetry(conn)
        if tel:
            section_header("Telemetry health", "Battery trend from correlated flight telemetry.", store.get_meta(conn, "run", {}).get("telemetry_source", "unknown").upper())
            st.line_chart(pd.DataFrame({"battery %": [t.battery_pct for t in tel]}))
    ch = store.get_meta(conn, "chroma", {})
    st.markdown(f'<div class="muted" style="margin-top:.5rem">Semantic index · {"online · " + str(ch.get("indexed", 0)) + " frames" if ch.get("available") else "keyword fallback"}</div>', unsafe_allow_html=True)
