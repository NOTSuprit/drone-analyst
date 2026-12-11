"""Lightweight cross-frame tracking.

Tracks use class plus normalized bbox-centroid continuity. This is intentionally
not an appearance/re-identification model: fast motion, occlusion, crossings,
large camera motion, or a changed YOLO class can still split one person into
multiple IDs. Identity merging by color/make/model is only applied to vehicles.
"""
import math
from schemas.models import Detection, Observation

VEHICLES = {"car", "truck", "bus", "motorcycle"}
MAX_CENTROID_DISTANCE = 0.20


def new_tracker() -> dict:
    return {"tracks": {}, "counters": {}}


def _centroid(d: Detection):
    return None if d.bbox is None else ((d.bbox[0] + d.bbox[2]) / 2, (d.bbox[1] + d.bbox[3]) / 2)


def assign_tracks(state: dict, dets: list[Detection], ts: float, max_gap_s: float = 120) -> list[Detection]:
    tracks = state["tracks"]
    pairs = []
    for i, d in enumerate(dets):
        c = _centroid(d)
        if c is None:
            continue
        for tid, t in tracks.items():
            dt = ts - t["ts"]
            if t["cls"] != d.object_class or dt <= 0 or dt > max_gap_s or t["c"] is None:
                continue
            dist = math.dist(c, t["c"])
            if dist <= MAX_CENTROID_DISTANCE + min(0.5, 0.01 * dt):
                pairs.append((dist, i, tid))
    used_d, used_t = set(), set()
    for _, i, tid in sorted(pairs):
        if i in used_d or tid in used_t:
            continue
        dets[i].track_id = tid
        used_d.add(i); used_t.add(tid)
    for i, d in enumerate(dets):
        if i not in used_d:
            n = state["counters"].get(d.object_class, 0) + 1
            state["counters"][d.object_class] = n
            d.track_id = f"{d.object_class}-{n}"
        tracks[d.track_id] = {"cls": d.object_class, "c": _centroid(d), "ts": ts}
    return dets


def propagate_attributes(observations: list[Observation]) -> None:
    """Attribute memory: attributes seen on any frame of a track are applied to all its frames."""
    best: dict[str, dict] = {}
    for o in sorted(observations, key=lambda o: o.ts):
        for d in o.detections:
            if d.track_id:
                best.setdefault(d.track_id, {}).update({k: v for k, v in d.attributes.items() if k in ("color", "make_model")})
    for o in observations:
        for d in o.detections:
            if d.track_id:
                for k, v in best[d.track_id].items():
                    d.attributes.setdefault(k, v)


def merge_tracks_by_identity(observations: list[Observation]) -> dict[str, str]:
    """Remap track ids so the same vehicle (class+colour+make/model) keeps one id. Returns the remap."""
    propagate_attributes(observations)
    first: dict[tuple, str] = {}
    remap: dict[str, str] = {}
    for o in sorted(observations, key=lambda o: o.ts):
        for d in o.detections:
            a = d.attributes
            if d.object_class in VEHICLES and a.get("color") and a.get("make_model") and d.track_id:
                key = (d.object_class, a["color"].lower(), a["make_model"].lower())
                tid = first.setdefault(key, d.track_id)
                if tid != d.track_id:
                    remap[d.track_id] = tid
    for o in observations:
        for d in o.detections:
            if d.track_id in remap:
                d.track_id = remap[d.track_id]
    return remap
