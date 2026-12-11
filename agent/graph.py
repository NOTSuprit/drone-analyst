"""LangGraph processing pipeline for uploaded video analysis.

ingest -> detect -> track -> describe -> identity -> telemetry -> persist -> analyze -> index
"""
import os
import uuid
from collections import Counter
from datetime import datetime
from typing import Any, Callable, TypedDict
from langgraph.graph import END, StateGraph

from agent.events import det_label
from agent.tracker import assign_tracks, merge_tracks_by_identity, new_tracker
from config.settings import DEFAULTS, RUNS_DIR, setting, store_path
from ingestion.telemetry import generate_fallback_telemetry
from ingestion.video import extract_frames, video_metadata
from schemas.models import Observation
from storage import store, vector, zones as zs

SOURCE = "LIVE_AI"
SOURCE_LABEL = "LIVE AI - YOLO detections + OpenAI vision/language output"


class LiveAIUnavailable(RuntimeError):
    pass


class PipelineState(TypedDict, total=False):
    conn: Any
    cfg: dict
    video_path: str
    video_start_ts: float
    interval_s: float
    max_frames: int
    telemetry: list
    out_dir: str
    detector_fn: Callable
    vlm_fn: Callable
    progress: Callable
    raw_frames: list
    observations: list
    vlm_frames: set
    info: dict
    warnings: list
def live_ready(need_detector=True, need_vlm=True) -> tuple[bool, list[str]]:
    missing = []
    if need_vlm and not setting("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    if need_detector:
        try:
            import ultralytics  # noqa: F401
        except ImportError:
            missing.append("ultralytics (pip install -r requirements.txt)")
    if need_vlm:
        try:
            import langchain_openai  # noqa: F401
        except ImportError:
            missing.append("langchain-openai (pip install -r requirements.txt)")
    return (not missing, missing)


def _prog(s, frac, msg):
    if s.get("progress"):
        s["progress"](min(max(frac, 0.0), 1.0), msg)


def ingest(s: PipelineState):
    out = {"warnings": [], "info": {"source": SOURCE}}
    out_dir = s.get("out_dir") or str(RUNS_DIR / uuid.uuid4().hex[:10])
    out["out_dir"] = out_dir
    ok, missing = live_ready(need_detector="detector_fn" not in s, need_vlm="vlm_fn" not in s)
    if not ok:
        raise LiveAIUnavailable("LIVE_AI needs: " + ", ".join(missing))
    meta = video_metadata(s["video_path"])
    frames, used = extract_frames(s["video_path"], os.path.join(out_dir, "frames"), s.get("interval_s", 2.0),
                                  s.get("max_frames", DEFAULTS["max_frames"]), start_epoch=s.get("video_start_ts", 0.0))
    out.update(raw_frames=frames)
    out["info"].update(video=meta, interval_used_s=round(used, 3), frames_extracted=len(frames))
    _prog(s, 0.1, f"Extracted {len(frames)} frames (every {used:.1f}s)")
    return out


def detect(s: PipelineState):
    cfg = s["cfg"]
    fn = s.get("detector_fn") or (lambda p: __import__("vision.detector", fromlist=["x"]).detect_objects(p, cfg["yolo_conf"], cfg["yolo_model"]))
    obs, n = [], len(s["raw_frames"])
    for i, f in enumerate(s["raw_frames"]):
        obs.append(Observation(frame_id=f["frame_id"], ts=f["ts"], description="", detections=list(fn(f["path"])),
                               source="yolo", image_path=store_path(f["path"])))
        _prog(s, 0.1 + 0.4 * (i + 1) / n, f"YOLO detection {i + 1}/{n}")
    return {"observations": obs}


def track(s: PipelineState):
    st = new_tracker()
    for o in sorted(s["observations"], key=lambda o: o.ts):
        assign_tracks(st, o.detections, o.ts, s["cfg"]["track_max_gap_s"])
    return {}


def describe(s: PipelineState):
    """Selective VLM: only on the first frame, when the object set changes, or after vlm_max_gap_s."""
    cfg, warnings = s["cfg"], list(s.get("warnings", []))
    vlm = s.get("vlm_fn")
    if vlm is None:
        from llm_config import pick_vision_llm
        from vision.vlm import describe_frame
        llm = pick_vision_llm()
        vlm = lambda p, d: describe_frame(p, d, llm)
    from vision.vlm import apply_attributes
    calls, errs, last_sig, last_ts, vlm_frames = 0, 0, None, None, set()
    obs = sorted(s["observations"], key=lambda o: o.ts)
    for i, o in enumerate(obs):
        sig = tuple(sorted(Counter(d.object_class for d in o.detections).items()))
        due = last_ts is None or sig != last_sig or o.ts - last_ts >= cfg["vlm_max_gap_s"]
        if due and sig and calls < cfg["max_vlm_calls"] and errs < 3:
            try:
                res = vlm(str(__import__("config.settings", fromlist=["x"]).resolve_path(o.image_path)), o.detections)
                o.description = res.description
                o.source = "yolo+vlm"
                apply_attributes(o.detections, res)
                vlm_frames.add(o.frame_id); calls += 1; errs = 0; last_sig, last_ts = sig, o.ts
            except Exception as e:                         # rate limit / API error: degrade, don't crash
                errs += 1
                warnings.append(f"VLM failed on {o.frame_id}: {type(e).__name__}: {str(e)[:120]}")
                if errs >= 3:
                    warnings.append("VLM disabled after 3 consecutive failures; remaining frames use YOLO only.")
        elif due and calls >= cfg["max_vlm_calls"] and "VLM call cap" not in " ".join(warnings):
            warnings.append(f"VLM call cap ({cfg['max_vlm_calls']}) reached; remaining frames use YOLO only.")
        _prog(s, 0.5 + 0.35 * (i + 1) / len(obs), f"Vision analysis {i + 1}/{len(obs)} (VLM calls: {calls})")
    info = {**s["info"], "vlm_calls": calls, "frames_analysed": len(obs)}
    return {"vlm_frames": vlm_frames, "warnings": warnings, "info": info}


def identity(s: PipelineState):
    obs = s["observations"]
    remap = merge_tracks_by_identity(obs)
    for o in obs:
        if not o.description:
            names = ", ".join(det_label(d.object_class, d.attributes) for d in o.detections) or "no tracked objects"
            o.description = f"[YOLO only] {names}"
    return {"info": {**s["info"], "tracks_merged": len(remap)}}


def telemetry_node(s: PipelineState):
    if s.get("telemetry"):
        return {"info": {**s["info"], "telemetry_source": "csv"}}
    ts = sorted(o.ts for o in s["observations"])
    return {"telemetry": generate_fallback_telemetry(ts, 98.0, 85.0),
            "info": {**s["info"], "telemetry_source": "fallback"}}


def persist(s: PipelineState):
    conn = s["conn"]
    store.reset_run(conn)
    store.save_run(conn, s["observations"], s["telemetry"], s["cfg"]["telemetry_tolerance_s"])
    configured_zones = zs.list_zones(conn)
    configured_rules = zs.list_rules(conn)
    store.set_meta(conn, "run", {"source": SOURCE, "source_label": SOURCE_LABEL, "created": datetime.now().isoformat(timespec="seconds"),
                                 "zones_configured": len(configured_zones), "rules_configured": len(configured_rules),
                                 **s["info"], "warnings": s.get("warnings", [])})
    _prog(s, 0.9, "Stored frames and telemetry")
    return {}


def analyze_node(s: PipelineState):
    res = store.analyze(s["conn"], s["cfg"])
    return {"info": {**s["info"], "events": len(res["events"]), "alerts": len(res["alerts"])}}


def summarize(conn, llm=None) -> tuple[str, str]:
    """Deterministic summary derived from the same stored tables shown by the dashboard."""
    st, objs, events, alerts = store.stats(conn), store.object_summary(conn), store.list_events(conn), store.list_alerts(conn)
    from ingestion.timeutil import fmt_full
    parts = [f"{o['entities']} {o['object_class']}{'s' if o['entities'] != 1 else ''}" for o in objs]
    top = max(alerts, key=lambda a: ["low", "medium", "high", "critical"].index(a["severity"]), default=None)
    if not st["frames"]:
        return "No video has been processed.", "template"
    alert_text = "No alerts triggered" if not alerts else f"{len(alerts)} alert(s) triggered"
    facts = (f"{st['frames']} frames from {fmt_full(st['first_ts'])} to {fmt_full(st['last_ts'])}; "
             f"{len(events)} event(s); entities: {', '.join(parts) or 'none'}; {alert_text}")
    if top:
        facts += f"; most severe: {top['description']}"
    return f"The video covers {facts}.", "template"


def index_node(s: PipelineState):
    conn = s["conn"]
    frames = store.query_frames(conn, limit=100000)
    try:
        n = vector.index_frames(store.namespace(conn), frames) if vector.available() else 0
        store.set_meta(conn, "chroma", {"indexed": n, "available": vector.available()})
    except Exception as e:
        store.set_meta(conn, "chroma", {"indexed": 0, "available": False, "error": str(e)[:200]})
    text, how = summarize(conn)
    store.set_meta(conn, "summary", {"text": text, "source": how})
    _prog(s, 1.0, "Done")
    return {}


def build_graph():
    g = StateGraph(PipelineState)
    for name, fn in [("ingest", ingest), ("detect", detect), ("track", track), ("describe", describe), ("identity", identity),
                     ("telemetry", telemetry_node), ("persist", persist), ("analyze", analyze_node), ("index", index_node)]:
        g.add_node(name, fn)
    g.set_entry_point("ingest")
    g.add_edge("ingest", "detect")
    g.add_edge("detect", "track")
    g.add_edge("track", "describe")
    g.add_edge("describe", "identity")
    g.add_edge("identity", "telemetry")
    for a, b in [("telemetry", "persist"), ("persist", "analyze"), ("analyze", "index"), ("index", END)]:
        g.add_edge(a, b)
    return g.compile()


_GRAPH = None


def run_pipeline(conn, **kw) -> dict:
    global _GRAPH
    if not kw.get("video_path"):
        raise ValueError("video_path is required; upload an MP4 before analyzing.")
    _GRAPH = _GRAPH or build_graph()
    state = {"conn": conn, "cfg": {**DEFAULTS, **kw.pop("cfg", {})}, **kw}
    final = _GRAPH.invoke(state)
    return {"info": final["info"], "warnings": final.get("warnings", [])}
