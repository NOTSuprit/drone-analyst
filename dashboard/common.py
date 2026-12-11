import os
from html import escape
import cv2
import streamlit as st
from config.settings import resolve_path, setting
from ingestion.timeutil import fmt_hm, fmt_hms
from schemas.models import Detection
from storage import store, zones as zs
from vision.render import overlay

SEV_COLOR = {"low": "#3B82F6", "medium": "#F59E0B", "high": "#F97316", "critical": "#EF4444"}
CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root{--navy:#07111f;--surface:#0d1a2b;--surface-2:#112238;--border:#20344c;--muted:#8da2bb;--text:#edf4fb;--cyan:#38bdf8;--green:#34d399;--amber:#fbbf24;--red:#fb7185}
html,body,[class*="css"]{font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
.stApp{background:var(--navy);color:var(--text)}
.stApp header{background:transparent}
.block-container{max-width:1500px;padding:2.3rem 3rem 4rem}
[data-testid="stSidebar"]{background:#091525;border-right:1px solid var(--border)}
[data-testid="stSidebar"]>div:first-child{padding:1.6rem 1rem}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:var(--muted)}
[data-testid="stSidebar"] .stRadio label{border-radius:8px;padding:.55rem .7rem;color:#a9bad0}
[data-testid="stSidebar"] .stRadio label:hover{background:#12243a;color:#fff}
[data-testid="stSidebar"] .stRadio label[data-checked="true"]{background:#12304b;color:#fff}
[data-testid="stSidebar"] .stRadio>div{gap:.2rem}
.ops-brand{display:flex;align-items:center;gap:.7rem;padding:.1rem .2rem 1.6rem}
.ops-logo{width:34px;height:34px;border-radius:10px;display:grid;place-items:center;background:#0e7490;color:#cffafe;font-size:1.1rem;box-shadow:0 0 0 1px #155e75}
.ops-brand-title{font-size:.95rem;font-weight:700;letter-spacing:.01em;color:#f8fafc}.ops-brand-sub{font-size:.68rem;color:#6f87a3;margin-top:2px;letter-spacing:.08em;text-transform:uppercase}
.page-kicker{font-size:.72rem;letter-spacing:.16em;text-transform:uppercase;font-weight:700;color:var(--cyan);margin-bottom:.35rem}
.page-title{font-size:2rem;line-height:1.12;font-weight:700;color:#f8fbff;letter-spacing:-.035em;margin:0}
.page-subtitle{color:var(--muted);font-size:.94rem;margin:.55rem 0 1.5rem;max-width:760px}
.section-title{font-size:1rem;font-weight:700;color:#f2f7fc;margin:.35rem 0 .15rem}.section-subtitle{font-size:.78rem;color:var(--muted);margin-bottom:.8rem}
.metric-card{background:linear-gradient(145deg,#102239,#0c192a);border:1px solid var(--border);border-radius:12px;padding:1rem 1.1rem;min-height:105px;box-shadow:0 8px 22px rgba(0,0,0,.12)}
.metric-label{font-size:.72rem;color:var(--muted);text-transform:uppercase;letter-spacing:.08em;font-weight:600}.metric-value{font-size:1.8rem;font-weight:700;color:#f8fbff;margin-top:.45rem;letter-spacing:-.04em}.metric-note{font-size:.72rem;color:#6f87a3;margin-top:.25rem}
.panel{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:1.15rem 1.25rem;margin:.45rem 0 1rem;box-shadow:0 10px 28px rgba(0,0,0,.12)}
.panel-header{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #1b2e44;padding-bottom:.75rem;margin-bottom:.9rem}.panel-title{font-weight:700;color:#f2f7fc}.panel-meta{font-size:.72rem;color:var(--muted)}
.source-bar{display:flex;align-items:center;gap:.65rem;padding:.72rem .9rem;border:1px solid #155e75;background:#0b3042;border-radius:10px;margin-bottom:1rem;color:#cffafe;font-size:.82rem}.source-dot{width:8px;height:8px;border-radius:50%;background:var(--green);box-shadow:0 0 0 4px rgba(52,211,153,.12)}
.badge{display:inline-flex;align-items:center;padding:3px 9px;border-radius:999px;font-size:.68rem;font-weight:700;letter-spacing:.05em;color:#fff}.card{border:1px solid var(--border);border-left:3px solid var(--c);background:#0d1a2b;padding:.78rem .95rem;border-radius:10px;margin-bottom:.55rem;color:#dce8f4}.alert-row{display:flex;gap:.65rem;align-items:flex-start}.alert-dot{width:8px;height:8px;border-radius:50%;background:var(--c);margin-top:.35rem;flex:none}
.stepper{display:flex;gap:.4rem;align-items:center;margin:0 0 1.25rem;overflow-x:auto}.step{display:flex;align-items:center;gap:.42rem;color:#60758e;font-size:.72rem;white-space:nowrap}.step-num{width:22px;height:22px;border:1px solid #36516d;border-radius:50%;display:grid;place-items:center;font-size:.68rem}.step.active{color:#e7f7ff;font-weight:600}.step.active .step-num{background:#0e7490;border-color:#38bdf8;color:#e0faff}.step.done{color:#83d9b6}.step.done .step-num{background:#14532d;border-color:#34d399;color:#d1fae5}.step-line{height:1px;background:#29415a;width:34px;flex:none}
.empty-state{border:1px dashed #2a425b;background:#0b1828;border-radius:14px;padding:2rem;text-align:center;color:var(--muted)}.empty-icon{font-size:1.6rem;color:#4c7496;margin-bottom:.4rem}.empty-title{font-weight:700;color:#dce8f4;margin-bottom:.3rem}.empty-copy{font-size:.82rem}
.zone-chip{display:inline-flex;align-items:center;gap:.4rem;padding:.4rem .62rem;border-radius:7px;background:#102b40;border:1px solid #1e5870;color:#c8f4ff;font-size:.76rem;margin:.2rem .25rem .2rem 0}.zone-chip span{color:#79a4bf}
.timeline{height:5px;background:#172b42;border-radius:9px;position:relative}.timeline-fill{height:100%;background:var(--cyan);border-radius:9px}
.stButton>button{border-radius:8px;border:1px solid #2b4662;background:#12263c;color:#e3edf6;font-weight:600;min-height:2.35rem}.stButton>button:hover{border-color:#38bdf8;color:#dff8ff;background:#15334c}.stButton>button[kind="primary"]{background:#0e7490;border-color:#38bdf8;color:#ecfeff}
.stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"]>div,.stMultiSelect div[data-baseweb="select"]>div,.stTextArea textarea{background:#0b1828!important;border-color:#28425d!important;color:#edf4fb!important;border-radius:8px!important}
.stFileUploader{background:#0b1828;border:1px dashed #345674;border-radius:11px;padding:.35rem}.stFileUploader:hover{border-color:#38bdf8}
.stDataFrame{border:1px solid var(--border);border-radius:10px;overflow:hidden}.stAlert{border-radius:9px}
.muted{color:var(--muted);font-size:.8rem}.good{color:var(--green)}.warn{color:var(--amber)}
</style>"""


def badge(sev: str) -> str:
    return f'<span class="badge" style="background:{SEV_COLOR.get(sev, "#666")}">{sev.upper()}</span>'


def page_header(kicker: str, title: str, subtitle: str = ""):
    st.markdown(f'<div class="page-kicker">{escape(kicker)}</div><h1 class="page-title">{escape(title)}</h1>'
                f'<div class="page-subtitle">{escape(subtitle)}</div>', unsafe_allow_html=True)


def section_header(title: str, subtitle: str = "", meta: str = ""):
    meta_html = f'<span class="panel-meta">{escape(meta)}</span>' if meta else ""
    st.markdown(f'<div class="panel-header"><div><div class="panel-title">{escape(title)}</div>'
                f'{f"<div class=\"section-subtitle\">{escape(subtitle)}</div>" if subtitle else ""}</div>{meta_html}</div>',
                unsafe_allow_html=True)


def metric_card(label: str, value, note: str = ""):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{escape(label)}</div><div class="metric-value">{escape(str(value))}</div>'
                f'{f"<div class=\"metric-note\">{escape(note)}</div>" if note else ""}</div>', unsafe_allow_html=True)


def empty_state(title: str, copy: str, icon: str = "◌"):
    st.markdown(f'<div class="empty-state"><div class="empty-icon">{escape(icon)}</div><div class="empty-title">{escape(title)}</div>'
                f'<div class="empty-copy">{escape(copy)}</div></div>', unsafe_allow_html=True)


def workflow_stepper(labels: list[str], active: int, completed: int = 0):
    bits = []
    for i, label in enumerate(labels, 1):
        state = "done" if i <= completed else "active" if i == active else ""
        bits.append(f'<div class="step {state}"><span class="step-num">{i}</span><span>{escape(label)}</span></div>')
        if i < len(labels):
            bits.append('<span class="step-line"></span>')
    st.markdown(f'<div class="stepper">{"".join(bits)}</div>', unsafe_allow_html=True)


def banner(conn):
    run = store.get_meta(conn, "run")
    if not run:
        st.info("No video analyzed yet. Open **Video Analysis** to upload an MP4 and start the analysis.")
        return
    st.markdown(f'<div class="source-bar"><span class="source-dot"></span><span><b>LIVE AI analysis</b> · {escape(run["source_label"])}</span></div>', unsafe_allow_html=True)
    for w in run.get("warnings", [])[:4]:
        st.warning(w)


def frame_image(conn, frame: dict, overlays=True, alert_zones=()):
    img = cv2.imread(str(resolve_path(frame["image_path"]))) if frame.get("image_path") else None
    if img is None:
        return None
    if overlays:
        img = overlay(img, zs.list_zones(conn), [Detection(**o) for o in frame["objects"]], alert_zones)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def thumb_grid(conn, frames, cols=4, caption_fn=None, overlays=True):
    for i in range(0, len(frames), cols):
        row = st.columns(cols)
        for c, f in zip(row, frames[i:i + cols]):
            img = frame_image(conn, f, overlays)
            with c:
                if img is not None:
                    st.image(img)
                source = "VLM" if f.get("source") == "yolo+vlm" else "YOLO only"
                st.caption(caption_fn(f) if caption_fn else f"{fmt_hms(f['ts'])} · {source} · {f['description'][:90]}")


def llm_if_allowed(conn):
    """Use the text LLM only when the uploaded-video workflow has a configured key."""
    if not setting("OPENAI_API_KEY"):
        return None
    try:
        from llm_config import pick_llm
        return pick_llm()
    except Exception:
        return None
