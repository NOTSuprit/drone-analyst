"""Group per-frame observations into events: one continuous presence of one entity in one zone."""
from collections import defaultdict
from ingestion.timeutil import fmt_hm, fmt_hms
from schemas.models import Observation
from schemas.pipeline import EventRecord


def det_label(cls: str, attrs: dict) -> str:
    color, mm = (attrs.get("color") or "").strip(), (attrs.get("make_model") or "").strip()
    if mm:
        return f"{color.title() + ' ' if color else ''}{mm}"
    if cls == "person":
        return "Person" + (f" ({color} clothing)" if color else "")
    return f"{color.title() + ' ' if color else ''}{cls.title()}"


def build_events(observations: list[Observation], gap_s: float = 90) -> list[EventRecord]:
    groups: dict[tuple, list] = defaultdict(list)
    for o in sorted(observations, key=lambda o: o.ts):
        for d in o.detections:
            tid = d.track_id or f"{d.object_class}-untracked"
            for z in (d.zone_names or [None]):
                groups[(tid, z)].append((o.ts, o.frame_id, d))
    seen_zones: dict = defaultdict(lambda: defaultdict(set))      # track -> ts -> zones seen at that ts
    for (tid, z), items in groups.items():
        for ts, _, _ in items:
            seen_zones[tid][ts].add(z)

    def left_zone_between(tid, zone, t0, t1):
        return any(t0 < ts < t1 and zone not in zs for ts, zs in seen_zones[tid].items())

    events = []
    for (tid, zone), items in groups.items():
        chunk = [items[0]]
        for it in items[1:] + [None]:
            if it is None or it[0] - chunk[-1][0] > gap_s or left_zone_between(tid, zone, chunk[-1][0], it[0]):
                attrs = {}
                for _, _, d in chunk:
                    attrs.update({k: v for k, v in d.attributes.items() if v})
                cls = chunk[0][2].object_class
                lab = det_label(cls, attrs)
                s, e = chunk[0][0], chunk[-1][0]
                events.append(EventRecord(
                    object_class=cls, track_id=tid, label=lab, zone_name=zone, start_ts=s, end_ts=e,
                    frame_ids=[c[1] for c in chunk], frame_ts=[c[0] for c in chunk],
                    summary=f"{lab} at {zone or 'monitored area'} {fmt_hms(s)}-{fmt_hms(e)} ({len(chunk)} frame{'s' if len(chunk) > 1 else ''})"))
                chunk = [it] if it else []
            else:
                chunk.append(it)
    return sorted(events, key=lambda e: (e.start_ts, e.track_id or ""))


def event_log_line(ev: EventRecord) -> str:
    return f"{ev.label} spotted at {ev.zone_name or 'monitored area'}, {fmt_hm(ev.start_ts)}."
