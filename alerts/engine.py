"""Rule evaluation over EVENTS (temporal evidence), never over a single frame.
Rules are data (ZoneRule rows). If there are no zones/rules, only global telemetry rules fire."""
import bisect
from ingestion.timeutil import fmt_hm, fmt_hms, minute_and_weekday
from schemas.models import Alert, Telemetry, Zone, ZoneRule
from schemas.pipeline import EventRecord


def _active(rule: ZoneRule, ts: float) -> bool:
    m, wd = minute_and_weekday(ts)
    return rule.schedule.is_active(m, wd)


def _dur(s: float) -> str:
    return f"{int(s // 60)} min {int(s % 60)} s" if s >= 60 else f"{int(s)} s"


def _upto(ev: EventRecord, ts: float) -> list[str]:
    return [f for f, t in zip(ev.frame_ids, ev.frame_ts) if t <= ts] or ev.frame_ids[:1]


def evaluate_zone_rules(events, zones: list[Zone], rules: list[ZoneRule], cooldown_s: float = 60) -> list[Alert]:
    names = {z.id: z.name for z in zones}
    alerts: list[Alert] = []
    zone_alerts: list[tuple[Alert, str, str]] = []
    for rule in rules:
        zname = names.get(rule.zone_id)
        if not rule.enabled or zname is None:
            continue
        evs = [e for e in events if e.zone_name == zname and e.object_class in rule.object_classes]
        if rule.rule_type == "loitering":
            for e in evs:
                act = [t for t in e.frame_ts if _active(rule, t)]
                if len(act) >= 2 and act[-1] - act[0] >= rule.dwell_seconds:      # needs multi-frame evidence
                    ts = act[0] + rule.dwell_seconds
                    alerts.append(Alert(alert_type="loitering", severity=rule.severity, ts=ts, zone_name=zname,
                        description=f"{e.label} loitering at {zname} since {fmt_hms(act[0])} "
                                    f"(>= {_dur(rule.dwell_seconds)} dwell, {len(act)} frames), {fmt_hm(ts)}.",
                        frame_ids=_upto(e, ts)))
        elif rule.rule_type in ("restricted_entry", "activity_in_schedule"):
            kind, verb = (("restricted_zone_entry", "entered restricted zone") if rule.rule_type == "restricted_entry"
                          else ("unexpected_activity", "detected during monitored hours in"))
            for e in evs:
                act = [t for t in e.frame_ts if _active(rule, t)]
                if act:
                    zone_alerts.append((Alert(alert_type=kind, severity=rule.severity, ts=act[0], zone_name=zname,
                        description=f"{e.label} {verb} {zname} at {fmt_hms(act[0])}.", frame_ids=_upto(e, act[0])),
                        e.object_class, e.label))
        elif rule.rule_type == "repeat_entry":
            by_track: dict = {}
            for e in sorted(evs, key=lambda e: e.start_ts):
                by_track.setdefault(e.track_id, []).append(e)
            for tid, lst in by_track.items():
                for n, e in enumerate(lst, 1):
                    if n > rule.max_entries and _active(rule, e.start_ts):
                        alerts.append(Alert(alert_type="repeat_entry", severity=rule.severity, ts=e.start_ts, zone_name=zname,
                            description=f"{e.label} entered {zname} {n} times today (limit {rule.max_entries}); latest {fmt_hms(e.start_ts)}.",
                            frame_ids=e.frame_ids[:1]))
    # A detector/tracker hiccup can split one continuous presence into adjacent
    # events. Keep the first alert and suppress only same-person/same-zone
    # fragments inside the short cooldown window. A later re-entry remains alertable.
    accepted: list[Alert] = []
    last_by_key: dict[tuple[str, str, str, str], Alert] = {}
    for alert, object_class, label in sorted(zone_alerts, key=lambda item: item[0].ts):
        key = (alert.alert_type, alert.zone_name or "", object_class, label)
        previous = last_by_key.get(key)
        if previous is not None and alert.ts - previous.ts <= cooldown_s:
            continue
        accepted.append(alert)
        last_by_key[key] = alert
    alerts.extend(accepted)
    return alerts


def evaluate_telemetry(telemetry: list[Telemetry], frames: list[tuple[str, float]], low=20, critical=10) -> list[Alert]:
    """Battery safety alerts: one alert per downward crossing; re-armed if battery recovers (>= low + 5)."""
    fts = [t for _, t in sorted(frames, key=lambda x: x[1])]
    fid = [f for f, _ in sorted(frames, key=lambda x: x[1])]

    def nearest(ts):
        if not fts:
            return []
        i = bisect.bisect_left(fts, ts)
        j = min((k for k in (i - 1, i) if 0 <= k < len(fts)), key=lambda k: abs(fts[k] - ts))
        return [fid[j]]

    out, level = [], 0          # level: 0 ok, 1 low, 2 critical
    for t in sorted(telemetry, key=lambda t: t.ts):
        new = 2 if t.battery_pct < critical else 1 if t.battery_pct < low else 0
        if t.battery_pct >= low + 5:
            level = 0
        if new > level:
            sev, name, thr = ("critical", "battery_critical", critical) if new == 2 else ("medium", "battery_low", low)
            out.append(Alert(alert_type=name, severity=sev, ts=t.ts, zone_name=None,
                description=f"Drone battery {t.battery_pct:.1f}% (< {thr}%) near {t.drone_zone or 'unknown position'} at {fmt_hms(t.ts)}; return to dock.",
                frame_ids=nearest(t.ts)))
            level = new
    return out


def evaluate_alerts(events, zones, rules, telemetry, frames, cfg) -> list[Alert]:
    alerts = evaluate_zone_rules(events, zones, rules, cfg.get("alert_cooldown_s", 60))
    alerts += evaluate_telemetry(telemetry, frames, cfg["battery_low_pct"], cfg["battery_critical_pct"])
    return sorted(alerts, key=lambda a: a.ts)
