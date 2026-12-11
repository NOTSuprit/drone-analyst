import os
import streamlit as st

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛰️", layout="wide")

from dashboard import alerts, chat, common, events, frames, overview, video, zones
from agent.graph import summarize
from storage import db, store


@st.cache_resource
def _shared_conn(path):
    return db.connect(path)


def get_conn():
    """DB_PATH set -> one shared persistent DB (local use). Otherwise an isolated in-memory DB per browser session,
    which is what ephemeral hosts like Streamlit Community Cloud need (no cross-visitor interference)."""
    path = os.getenv("DB_PATH", "").strip()
    if path:
        return _shared_conn(path)
    if "conn" not in st.session_state:
        st.session_state["conn"] = db.connect(":memory:")
    return st.session_state["conn"]


PAGES = {"Overview": overview, "Video Analysis": video, "Event Logs": events, "Security Alerts": alerts,
         "Frame Explorer": frames, "Zones & Rules": zones, "Agent Chat": chat}

st.markdown(common.CSS, unsafe_allow_html=True)
conn = get_conn()
if store.stats(conn)["frames"]:
    summary_text, summary_source = summarize(conn)
    if store.get_meta(conn, "summary", {}).get("text") != summary_text:
        store.set_meta(conn, "summary", {"text": summary_text, "source": summary_source})
with st.sidebar:
    st.markdown('<div class="ops-brand"><div class="ops-logo">⌁</div><div><div class="ops-brand-title">Drone Security</div><div class="ops-brand-sub">Operations center</div></div></div>', unsafe_allow_html=True)
    page = st.radio("Navigate", list(PAGES), index=1, label_visibility="collapsed")
    st.markdown('<div class="muted" style="padding:.8rem .2rem 0;border-top:1px solid #1b2e44">LIVE AI pipeline<br><span class="good">● Ready for video input</span></div>', unsafe_allow_html=True)
PAGES[page].render(conn)
