import pytest
from agent.zone_nl import apply_instruction, looks_like_zone_command, parse_zone_command, region_polygon, REGION_BOXES
from schemas.models import Schedule, Zone
from storage import db, store, zones as zs

NIGHT = Schedule(start="22:00", end="05:00")


@pytest.fixture
def conn():
    c = db.connect()
    zs.create_zone(c, Zone(name="Main Gate", polygon=region_polygon("left third")))
    zs.add_rule(c, zs.get_zone_by_name(c, "Main Gate").id, __import__("schemas.models", fromlist=["x"]).ZoneRule(
        rule_type="loitering", dwell_seconds=180, schedule=NIGHT))
    return c


def parse(c, t):
    return parse_zone_command(t, zs.list_zones(c))


def test_create_restricted_region_with_night_schedule(conn):
    i = parse(conn, "Mark the top-right quarter as a restricted zone at night called Roof Edge")
    assert i.action == "create_zone" and i.zone_name == "Roof Edge" and i.polygon == region_polygon("top-right quarter")
    assert i.rule.rule_type == "restricted_entry" and i.rule.schedule.start == "22:00" and i.rule.schedule.end == "05:00"
    assert "Created zone" in apply_instruction(conn, i)
    assert zs.get_zone_by_name(conn, "roof edge") and zs.list_rules(conn, zs.get_zone_by_name(conn, "Roof Edge").id)


def test_loitering_with_duration_and_explicit_times(conn):
    i = parse(conn, "restrict the bottom half, alert on people loitering for 2 minutes between 10pm and 6:30am, severity critical")
    assert i.rule.rule_type == "loitering" and i.rule.dwell_seconds == 120 and i.rule.severity == "critical"
    assert (i.rule.schedule.start, i.rule.schedule.end) == ("22:00", "06:30") and i.rule.object_classes == ["person"]


def test_vehicles_class_expansion(conn):
    i = parse(conn, "make the left third a restricted zone for vehicles")
    assert i.action == "clarify" or set(i.rule.object_classes) == {"car", "truck", "motorcycle", "bus"}


def test_unlocatable_area_asks_for_clarification(conn):
    i = parse(conn, "mark the area near the red car as restricted")
    assert i.action == "clarify" and "draw" in i.clarification_question.lower()
    assert zs.list_zones(conn).__len__() == 1                      # nothing was created


def test_invalid_time_window_clarifies(conn):
    assert parse(conn, "restrict the top half between 25:00 and 5am").action == "clarify"


def test_duplicate_name_clarifies(conn):
    assert parse(conn, "restrict the right half called main gate").action == "clarify"


def test_update_rule_changes_only_given_field(conn):
    i = parse(conn, "change loitering time of Main Gate to 5 minutes")
    assert i.action == "update_rule"
    apply_instruction(conn, i)
    r = zs.list_rules(conn)[0]
    assert r.dwell_seconds == 300 and r.schedule.start == "22:00" and r.object_classes == ["person"]


def test_delete_zone_and_unknown_zone(conn):
    assert parse(conn, "delete zone Nowhere").action == "clarify"
    i = parse(conn, "delete zone Main Gate")
    assert i.action == "delete_zone" and "Deleted" in apply_instruction(conn, i)
    assert zs.list_zones(conn) == [] and zs.list_rules(conn) == []


def test_llm_output_is_validated_not_trusted(conn):
    from schemas.pipeline import NLZoneParse
    class L:
        def with_structured_output(self, s):
            class R:
                def invoke(self, p): return NLZoneParse(action="create_zone", zone_name="X", region=None)   # LLM gave no known region
            return R()
    i = parse_zone_command("restrict somewhere", zs.list_zones(conn), L())
    assert i.action == "clarify"


def test_all_regions_are_valid_polygons():
    for name in REGION_BOXES:
        Zone(name=name, polygon=region_polygon(name))


def test_command_detection():
    assert looks_like_zone_command("restrict the left third at night") and not looks_like_zone_command("show all truck events")
    assert not looks_like_zone_command("which zone had the most activity?")
