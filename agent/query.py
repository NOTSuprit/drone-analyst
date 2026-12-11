"""LangGraph question-answering agent over the stored results: plan -> tools -> answer.
Planner/answerer use the text LLM when configured (grounded in tool output only); otherwise deterministic rules."""
import json
import re
from typing import Any, TypedDict
from langgraph.graph import END, StateGraph
from ingestion.timeutil import fmt_hm, fmt_hms
from schemas.pipeline import QueryPlan
from storage import store, vector
from storage import zones as zs

SYN = {"truck": "truck", "trucks": "truck", "pickup": "truck", "f150": "truck", "car": "car", "cars": "car", "sedan": "car",
       "vehicle": "vehicle", "vehicles": "vehicle", "person": "person", "people": "person", "man": "person", "pedestrian": "person",
       "human": "person", "motorcycle": "motorcycle", "motorbike": "motorcycle", "bike": "motorcycle", "bus": "bus", "bicycle": "bicycle"}


class QState(TypedDict, total=False):
    question: str
    conn: Any
    llm: Any
    plan: QueryPlan
    result: dict
    answer: str
    answered_by: str
    frames: list


def rule_plan(q: str, zones) -> QueryPlan:
    t = q.lower()
    cls = next((SYN[w] for w in re.findall(r"[a-z0-9]+", t) if w in SYN), None)
    times = re.findall(r"\b(\d{1,2}):(\d{2})\b", t)
    zone = next((z.name for z in sorted(zones, key=lambda z: -len(z.name)) if z.name.lower() in t), None)
    kw = dict(object_class=cls, zone=zone)
    if len(times) >= 2:
        kw.update(start_time="%02d:%s" % (int(times[0][0]), times[0][1]), end_time="%02d:%s" % (int(times[1][0]), times[1][1]))
    if re.search(r"alert|alarm|incident|warning|suspicious|security", t):
        return QueryPlan(intent="alerts", **kw)
    if re.search(r"battery|telemetry|altitude|drone|speed", t):
        return QueryPlan(intent="telemetry", **kw)
    if re.search(r"what objects|which objects|objects (were|are)|what (was|is) in|list (the )?objects|what did you see|detected", t):
        return QueryPlan(intent="objects_summary", **kw)
    if kw.get("start_time"):
        return QueryPlan(intent="frames_by_time", **kw)
    if zone:
        return QueryPlan(intent="zone_activity", **kw)
    if cls:
        return QueryPlan(intent="frames_by_object", **kw)
    if re.search(r"summar|overview|what happened|tell me about", t):
        return QueryPlan(intent="video_summary")
    return QueryPlan(intent="search", text=q)


def plan_node(s: QState):
    zones = zs.list_zones(s["conn"])
    plan = None
    if s.get("llm") is not None:
        try:
            from llm_config import structured
            plan = structured(s["llm"], QueryPlan).invoke(
                f"Plan a database query for this question about drone footage. Known zones: {[z.name for z in zones]}. "
                f"object_class in person|car|truck|motorcycle|bus|bicycle|vehicle. Times as HH:MM. Question: {s['question']}")
        except Exception:
            plan = None
    return {"plan": plan or rule_plan(s["question"], zones)}


def tools_node(s: QState):
    c, p = s["conn"], s["plan"]
    r: dict = {}
    if p.intent == "objects_summary":
        r = {"objects": store.object_summary(c), "stats": store.stats(c)}
    elif p.intent in ("frames_by_object", "zone_activity"):
        r = {"events": store.list_events(c, p.object_class, p.zone), "frames": store.query_frames(c, p.object_class, p.zone, limit=60)}
    elif p.intent == "frames_by_time":
        r = {"frames": store.query_frames(c, p.object_class, p.zone, tod_from=p.start_time, tod_to=p.end_time, limit=100),
             "alerts": [a for a in store.list_alerts(c) if p.start_time <= fmt_hm(a["ts"]) <= p.end_time]}
    elif p.intent == "alerts":
        al = store.list_alerts(c)
        if p.zone:
            al = [a for a in al if (a["zone_name"] or "").lower() == p.zone.lower()]
        r = {"alerts": al}
    elif p.intent == "telemetry":
        t = store.load_telemetry(c)
        r = {"telemetry": {"samples": len(t), "battery_start": t[0].battery_pct, "battery_end": t[-1].battery_pct,
                           "battery_min": min(x.battery_pct for x in t), "altitude_min": min(x.altitude_m for x in t),
                           "altitude_max": max(x.altitude_m for x in t)} if t else None,
             "alerts": [a for a in store.list_alerts(c) if a["alert_type"].startswith("battery")]}
    elif p.intent == "video_summary":
        r = {"summary": store.get_meta(c, "summary", {}), "stats": store.stats(c)}
    else:
        ids = vector.search(store.namespace(c), p.text or s["question"]) if vector.available() else []
        if ids:
            r = {"frames": [store.get_frame(c, i) for i in ids if store.get_frame(c, i)], "method": "semantic (ChromaDB)"}
        else:
            words = [w for w in re.findall(r"[a-z0-9]+", (p.text or "").lower()) if len(w) > 3]
            fr = []
            for w in words:
                fr += store.query_frames(c, text=w, limit=20)
            r = {"frames": list({f["frame_id"]: f for f in fr}.values()), "method": "keyword fallback (SQLite)"}
    return {"result": r}


def format_answer(p: QueryPlan, r: dict) -> str:
    if p.intent == "objects_summary":
        if not r["objects"]:
            return "No objects have been logged yet. Process a video first."
        return "Objects seen: " + "; ".join(f"{o['entities']} {o['object_class']} ({o['labels']})" for o in r["objects"]) + "."
    if p.intent in ("frames_by_object", "zone_activity"):
        ev = r["events"]
        if not ev:
            return "No matching events found."
        head = f"{len(ev)} event(s) across {len(r['frames'])} frame(s):"
        return head + "\n" + "\n".join(f"- {e['label']} at {e['zone_name'] or 'monitored area'}, {fmt_hms(e['start_ts'])}"
                                       + (f" to {fmt_hms(e['end_ts'])}" if e['end_ts'] != e['start_ts'] else "") for e in ev[:15])
    if p.intent == "frames_by_time":
        fr = r["frames"]
        if not fr:
            return f"No frames between {p.start_time} and {p.end_time}."
        lines = [f"- {fmt_hms(f['ts'])}: {f['description']}" for f in fr[:15]]
        al = [f"- ALERT {fmt_hms(a['ts'])} [{a['severity']}] {a['description']}" for a in r["alerts"]]
        return f"{len(fr)} frame(s) between {p.start_time} and {p.end_time}:\n" + "\n".join(lines + al)
    if p.intent == "alerts":
        al = r["alerts"]
        return "No alerts raised." if not al else f"{len(al)} alert(s):\n" + "\n".join(f"- [{a['severity'].upper()}] {fmt_hms(a['ts'])} {a['description']}" for a in al)
    if p.intent == "telemetry":
        t = r["telemetry"]
        if not t:
            return "No telemetry stored."
        return (f"{t['samples']} telemetry samples; battery {t['battery_start']}% -> {t['battery_end']}% (min {t['battery_min']}%), "
                f"altitude {t['altitude_min']}-{t['altitude_max']} m." + (f" {len(r['alerts'])} battery alert(s) raised." if r["alerts"] else ""))
    if p.intent == "video_summary":
        return (r["summary"] or {}).get("text") or "No video has been processed yet."
    fr = r.get("frames", [])
    return (f"Top matches ({r.get('method')}):\n" + "\n".join(f"- {fmt_hms(f['ts'])}: {f['description']}" for f in fr[:10])) if fr else \
        "I couldn't map that question to the stored data. Try: 'show all truck events', 'what objects were in the video?', 'what happened between 12:00 and 12:10?', or 'list alerts'."


def answer_node(s: QState):
    det = format_answer(s["plan"], s["result"])
    frames = s["result"].get("frames", [])[:12]
    if s.get("llm") is not None and s["plan"].intent != "search":
        try:
            data = json.dumps({k: v for k, v in s["result"].items() if k != "frames"}, default=str)[:3500]
            txt = s["llm"].invoke("Answer the question using ONLY this data (do not invent facts). Be concise, cite times.\n"
                                  f"Question: {s['question']}\nData: {data}\nPre-formatted facts:\n{det[:2000]}").content
            return {"answer": txt, "answered_by": "LLM, grounded in database query results", "frames": frames}
        except Exception:
            pass
    return {"answer": det, "answered_by": "rule-based (no LLM)", "frames": frames}


_G = None


def ask(conn, question: str, llm=None) -> dict:
    global _G
    if _G is None:
        g = StateGraph(QState)
        g.add_node("plan", plan_node); g.add_node("tools", tools_node); g.add_node("answer", answer_node)
        g.set_entry_point("plan"); g.add_edge("plan", "tools"); g.add_edge("tools", "answer"); g.add_edge("answer", END)
        _G = g.compile()
    out = _G.invoke({"question": question, "conn": conn, "llm": llm})
    return {"answer": out["answer"], "answered_by": out["answered_by"], "frames": out["frames"], "plan": out["plan"]}
