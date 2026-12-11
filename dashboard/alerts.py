import streamlit as st
from dashboard.common import SEV_COLOR, badge, banner, empty_state, page_header, section_header, thumb_grid
from ingestion.timeutil import fmt_full
from storage import store


def render(conn):
    page_header("THREAT MONITORING", "Security alerts", "Prioritized signals generated from stored events, configured rules and telemetry.")
    banner(conn)
    sev = st.multiselect("Severity", ["critical", "high", "medium", "low"], default=["critical", "high", "medium", "low"])
    alerts = [a for a in store.list_alerts(conn) if a["severity"] in sev]
    order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    alerts.sort(key=lambda a: (order[a["severity"]], a["ts"]))
    section_header("Alert feed", "Filter by severity and inspect related frame evidence.", f"{len(alerts)} MATCHING")
    if not alerts:
        empty_state("No alerts match", "The current filters returned no security signals.", "✓")
    for a in alerts:
        st.markdown(f'<div class="card" style="--c:{SEV_COLOR[a["severity"]]}">{badge(a["severity"])} '
                    f'<b>{a["alert_type"].replace("_", " ").title()}</b> &nbsp; {fmt_full(a["ts"])} &nbsp; '
                    f'<i>{a["zone_name"] or "drone / global"}</i><br>{a["description"]}</div>', unsafe_allow_html=True)
        with st.expander(f"Related frames ({len(a['frame_ids'])})"):
            fr = [store.get_frame(conn, f) for f in a["frame_ids"][-6:]]
            thumb_grid(conn, [f for f in fr if f], cols=3)
