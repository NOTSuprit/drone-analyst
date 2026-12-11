"""SQLite persistence + queries (source of truth). Analysis (zone tagging -> events -> alerts) is derived
data that can be recomputed at any time from stored frames, so editing zones/rules re-analyses instantly."""
import json
import uuid
from typing import Optional
from agent.events import build_events
from alerts.engine import evaluate_alerts
from config.settings import DEFAULTS
from ingestion.telemetry import correlate
from schemas.models import Alert, Detection, Observation, Telemetry
from schemas.pipeline import EventRecord
from storage import zones as zs
from vision.geometry import zones_for_bbox

VEHICLES = ["car", "truck", "motorcycle", "bus"]


def set_meta(conn, key, value):
    conn.execute("INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, json.dumps(value)))
    conn.commit()


def get_meta(conn, key, default=None):
    r = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(r["value"]) if r else default


def namespace(conn) -> str:
    ns = get_meta(conn, "ns")
    if not ns:
        ns = uuid.uuid4().hex[:12]
        set_meta(conn, "ns", ns)
    return ns


def reset_run(conn, keep_zones=True):
    for t in ("frame_objects", "frames", "telemetry", "events", "alerts"):
        conn.execute(f"DELETE FROM {t}")
    if not keep_zones:
        conn.execute("DELETE FROM zones")
    conn.commit()


def save_run(conn, observations: list[Observation], telemetry: list[Telemetry], tol=None):
    tol = tol or DEFAULTS["telemetry_tolerance_s"]
    tel = sorted(telemetry, key=lambda t: t.ts)
    conn.executemany("INSERT OR REPLACE INTO telemetry VALUES(?,?,?,?,?,?,?,?)",
                     [(t.ts, t.lat, t.lon, t.altitude_m, t.speed_mps, t.battery_pct, t.heading_deg, t.drone_zone) for t in tel])
    for o in observations:
        c = correlate(o.ts, tel, tol)
        conn.execute("INSERT OR REPLACE INTO frames(frame_id,ts,description,objects_json,image_path,source,telemetry_ts) VALUES(?,?,?,?,?,?,?)",
                     (o.frame_id, o.ts, o.description, json.dumps([d.model_dump() for d in o.detections]),
                      o.image_path, o.source, c.ts if c else None))
    conn.commit()


def load_observations(conn) -> list[Observation]:
    return [Observation(frame_id=r["frame_id"], ts=r["ts"], description=r["description"] or "",
                        detections=[Detection(**d) for d in json.loads(r["objects_json"] or "[]")],
                        source=r["source"], image_path=r["image_path"])
            for r in conn.execute("SELECT * FROM frames ORDER BY ts")]


def load_telemetry(conn) -> list[Telemetry]:
    return [Telemetry(**dict(r)) for r in conn.execute("SELECT * FROM telemetry ORDER BY ts")]


def analyze(conn, cfg=None) -> dict:
    """Zone-tag detections, aggregate events, evaluate alerts, persist derived tables."""
    cfg = {**DEFAULTS, **(cfg or {})}
    zones, rules = zs.list_zones(conn), zs.list_rules(conn)
    obs, tel = load_observations(conn), load_telemetry(conn)
    for o in obs:
        for d in o.detections:
            d.zone_names = zones_for_bbox(d.bbox, zones) if d.bbox else []
    events = build_events(obs, cfg["event_gap_s"])
    alerts = evaluate_alerts(events, zones, rules, tel, [(o.frame_id, o.ts) for o in obs], cfg)
    for t in ("events", "alerts", "frame_objects"):
        conn.execute(f"DELETE FROM {t}")
    frame_event: dict[str, int] = {}
    for e in events:
        cur = conn.execute("INSERT INTO events(object_class,track_id,zone_name,start_ts,end_ts,summary,label,frame_ids_json,frame_ts_json) VALUES(?,?,?,?,?,?,?,?,?)",
                           (e.object_class, e.track_id, e.zone_name, e.start_ts, e.end_ts, e.summary, e.label,
                            json.dumps(e.frame_ids), json.dumps(e.frame_ts)))
        e.id = cur.lastrowid
        for f in e.frame_ids:
            frame_event.setdefault(f, e.id)
    for a in alerts:
        conn.execute("INSERT INTO alerts(alert_type,severity,ts,zone_name,description,frame_ids_json) VALUES(?,?,?,?,?,?)",
                     (a.alert_type, a.severity, a.ts, a.zone_name, a.description, json.dumps(a.frame_ids)))
    for o in obs:
        for d in o.detections:
            for z in (d.zone_names or [None]):
                conn.execute("INSERT INTO frame_objects VALUES(?,?,?,?)", (o.frame_id, d.object_class, d.track_id, z))
        conn.execute("UPDATE frames SET objects_json=?, event_id=? WHERE frame_id=?",
                     (json.dumps([d.model_dump() for d in o.detections]), frame_event.get(o.frame_id), o.frame_id))
    conn.commit()
    return {"events": events, "alerts": alerts}


def _row_frame(r) -> dict:
    d = dict(r)
    d["objects"] = json.loads(d.pop("objects_json") or "[]")
    return d


def expand_classes(name: Optional[str]) -> Optional[list[str]]:
    if not name:
        return None
    n = name.lower().strip()
    return VEHICLES if n in ("vehicle", "vehicles") else [n.rstrip("s") if n.endswith("s") and n != "bus" else n]


def query_frames(conn, object_class=None, zone=None, ts_from=None, ts_to=None, tod_from=None, tod_to=None,
                 text=None, track_id=None, limit=500) -> list[dict]:
    where, args = [], []
    join = ""
    classes = [object_class] if isinstance(object_class, str) and object_class not in ("vehicle", "vehicles") else \
        (VEHICLES if object_class in ("vehicle", "vehicles") else object_class)
    if classes or zone or track_id:
        join = " JOIN frame_objects o ON o.frame_id=f.frame_id"
    if classes:
        where.append(f"o.object_class IN ({','.join('?' * len(classes))})"); args += list(classes)
    if zone:
        where.append("o.zone_name = ? COLLATE NOCASE"); args.append(zone)
    if track_id:
        where.append("o.track_id = ?"); args.append(track_id)
    if ts_from is not None:
        where.append("f.ts >= ?"); args.append(ts_from)
    if ts_to is not None:
        where.append("f.ts <= ?"); args.append(ts_to)
    if tod_from and tod_to:
        tod = "strftime('%H:%M', f.ts, 'unixepoch')"
        where.append(f"({tod} BETWEEN ? AND ?)" if tod_from <= tod_to else f"({tod} >= ? OR {tod} <= ?)")
        args += [tod_from, tod_to]
    if text:
        where.append("(f.description LIKE ? OR f.objects_json LIKE ?)"); args += [f"%{text}%"] * 2
    q = f"SELECT DISTINCT f.* FROM frames f{join}" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY f.ts LIMIT ?"
    return [_row_frame(r) for r in conn.execute(q, args + [limit])]


def get_frame(conn, frame_id):
    r = conn.execute("SELECT * FROM frames WHERE frame_id=?", (frame_id,)).fetchone()
    return _row_frame(r) if r else None


def frame_telemetry(conn, frame: dict) -> Optional[dict]:
    if frame.get("telemetry_ts") is None:
        return None
    r = conn.execute("SELECT * FROM telemetry WHERE ts=?", (frame["telemetry_ts"],)).fetchone()
    return dict(r) if r else None


def list_events(conn, object_class=None, zone=None, text=None, limit=1000) -> list[dict]:
    where, args = [], []
    if object_class:
        cl = expand_classes(object_class); where.append(f"object_class IN ({','.join('?' * len(cl))})"); args += cl
    if zone:
        where.append("zone_name = ? COLLATE NOCASE"); args.append(zone)
    if text:
        where.append("(label LIKE ? OR summary LIKE ? OR track_id LIKE ?)"); args += [f"%{text}%"] * 3
    q = "SELECT * FROM events" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY start_ts LIMIT ?"
    out = []
    for r in conn.execute(q, args + [limit]):
        d = dict(r); d["frame_ids"] = json.loads(d.pop("frame_ids_json") or "[]"); d["frame_ts"] = json.loads(d.pop("frame_ts_json") or "[]")
        out.append(d)
    return out


def list_alerts(conn, severity=None) -> list[dict]:
    q, args = "SELECT * FROM alerts", ()
    if severity:
        q, args = q + " WHERE severity=?", (severity,)
    out = []
    for r in conn.execute(q + " ORDER BY ts", args):
        d = dict(r); d["frame_ids"] = json.loads(d.pop("frame_ids_json") or "[]"); out.append(d)
    return out


def stats(conn) -> dict:
    c = lambda t: conn.execute(f"SELECT COUNT(*) n FROM {t}").fetchone()["n"]
    sev = {r["severity"]: r["n"] for r in conn.execute("SELECT severity, COUNT(*) n FROM alerts GROUP BY severity")}
    rng = conn.execute("SELECT MIN(ts) a, MAX(ts) b FROM frames").fetchone()
    return {"frames": c("frames"), "events": c("events"), "alerts": c("alerts"), "telemetry": c("telemetry"),
            "zones": c("zones"), "alerts_by_severity": sev, "first_ts": rng["a"], "last_ts": rng["b"]}


def object_summary(conn) -> list[dict]:
    rows = conn.execute("""SELECT object_class, COUNT(DISTINCT track_id) entities, COUNT(*) events, MIN(start_ts) first_ts, MAX(end_ts) last_ts,
                           GROUP_CONCAT(DISTINCT label) labels FROM events GROUP BY object_class ORDER BY object_class""")
    return [dict(r) for r in rows]
