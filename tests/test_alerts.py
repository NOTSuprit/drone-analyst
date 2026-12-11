from conftest import GATE_ZONE, at, loiter_rule, obs_series
from agent.events import build_events
from alerts.engine import evaluate_alerts, evaluate_telemetry, evaluate_zone_rules
from config.settings import DEFAULTS
from ingestion.timeutil import fmt_hm
from schemas.models import Schedule, Telemetry, ZoneRule

Z = [GATE_ZONE]


def alerts_for(obs, rules):
    return evaluate_zone_rules(build_events(obs), Z, rules)


def test_single_frame_never_triggers_loitering():
    assert alerts_for(obs_series(at(0, 1), 1), [loiter_rule()]) == []


def test_short_presence_below_threshold_no_alert():
    assert alerts_for(obs_series(at(22, 30), 3), [loiter_rule()]) == []          # 60 s < 180 s


def test_midnight_loitering_alert_at_0001():
    a = alerts_for(obs_series(at(23, 58), 14), [loiter_rule()])
    assert len(a) == 1 and a[0].alert_type == "loitering" and a[0].severity == "high"
    assert fmt_hm(a[0].ts) == "00:01" and a[0].zone_name == "Main Gate"
    assert "loitering at Main Gate" in a[0].description
    assert a[0].frame_ids and len(a[0].frame_ids) <= 14


def test_daytime_loitering_ignored_by_schedule():
    assert alerts_for(obs_series(at(13, 0), 11), [loiter_rule()]) == []


def test_schedule_boundary_counts_only_active_time():
    a = alerts_for(obs_series(at(21, 58), 14), [loiter_rule()])                   # active from 22:00
    assert len(a) == 1 and fmt_hm(a[0].ts) == "22:03"


def test_loitering_without_schedule_is_always_on():
    a = alerts_for(obs_series(at(13, 0), 8), [loiter_rule(sched=Schedule())])
    assert len(a) == 1 and fmt_hm(a[0].ts) == "13:03"


def test_gap_resets_dwell():
    o = obs_series(at(23, 0), 3) + obs_series(at(23, 20), 3, prefix="b")           # two short visits
    assert alerts_for(o, [loiter_rule()]) == []


def test_restricted_entry_vehicle_only_rule():
    rule = ZoneRule(rule_type="restricted_entry", object_classes=["car", "truck"], schedule=Schedule(start="22:00", end="05:00"), severity="medium", zone_id=1)
    assert alerts_for(obs_series(at(23, 15), 2, cls="car", tid="car-1"), [rule])[0].alert_type == "restricted_zone_entry"
    assert alerts_for(obs_series(at(23, 15), 2), [rule]) == []                      # person not covered
    assert alerts_for(obs_series(at(12, 15), 2, cls="car", tid="car-1"), [rule]) == []   # outside schedule


def test_restricted_entry_fragments_are_deduplicated_within_cooldown():
    rule = ZoneRule(rule_type="restricted_entry", object_classes=["person"],
                    schedule=Schedule(start="22:00", end="05:00"), zone_id=1)
    fragments = (obs_series(at(23, 0), 2, tid="person-1") +
                 obs_series(at(23, 1), 2, tid="person-2", prefix="b"))
    alerts = alerts_for(fragments, [rule])
    assert len(alerts) == 1


def test_restricted_entry_rearms_after_meaningful_cooldown():
    rule = ZoneRule(rule_type="restricted_entry", object_classes=["person"],
                    schedule=Schedule(start="22:00", end="05:00"), zone_id=1)
    visits = (obs_series(at(23, 0), 2, tid="person-1") +
              obs_series(at(23, 2), 2, tid="person-2", prefix="b"))
    assert len(alerts_for(visits, [rule])) == 2


def test_disabled_rule_is_skipped():
    r = loiter_rule(); r.enabled = False
    assert alerts_for(obs_series(at(23, 58), 14), [r]) == []


def test_repeat_entry():
    o = obs_series(at(12, 0), 2, cls="truck", tid="truck-1") + obs_series(at(15, 0), 2, cls="truck", tid="truck-1", prefix="b")
    rule = ZoneRule(rule_type="repeat_entry", object_classes=["truck"], max_entries=1, zone_id=1)
    a = alerts_for(o, [rule])
    assert len(a) == 1 and fmt_hm(a[0].ts) == "15:00" and "2 times" in a[0].description


def tel(vals, start=0):
    return [Telemetry(ts=start + i * 60, lat=1, lon=1, altitude_m=40, speed_mps=0, battery_pct=v, heading_deg=0) for i, v in enumerate(vals)]


def test_battery_low_then_critical_once_each():
    a = evaluate_telemetry(tel([50, 25, 19, 15, 9, 8]), [], 20, 10)
    assert [x.alert_type for x in a] == ["battery_low", "battery_critical"] and a[1].severity == "critical"


def test_battery_rearms_after_recharge():
    a = evaluate_telemetry(tel([50, 15, 90, 12]), [], 20, 10)
    assert [x.alert_type for x in a] == ["battery_low", "battery_low"]


def test_no_zones_only_global_alerts_fire():
    o = obs_series(at(23, 58), 14, zones=())
    ev = build_events(o)
    a = evaluate_alerts(ev, [], [], tel([95, 5]), [], DEFAULTS)
    assert ev and [x.alert_type for x in a] == ["battery_low", "battery_critical"][:0] + ["battery_critical"]
