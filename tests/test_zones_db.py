import pytest
from schemas.models import Zone, ZoneRule, Schedule, ZoneInstruction
from storage import db, zones as zs

SQ = [(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)]

@pytest.fixture
def conn(): return db.connect(":memory:")

def test_empty_by_default(conn):
    assert zs.list_zones(conn) == [] and zs.list_rules(conn) == []

def test_crud_and_cascade(conn):
    z = zs.create_zone(conn, Zone(name="Main Gate", polygon=SQ, ref_width=640, ref_height=360))
    r = zs.add_rule(conn, z.id, ZoneRule(rule_type="loitering", dwell_seconds=180,
                    schedule=Schedule(start="22:00", end="05:00"), severity="high"))
    assert zs.list_rules(conn, z.id)[0].dwell_seconds == 180
    zs.update_rule(conn, r.id, r.model_copy(update={"dwell_seconds": 300}))
    assert zs.list_rules(conn)[0].dwell_seconds == 300
    zs.update_zone(conn, z.id, name="North Gate")
    assert zs.get_zone_by_name(conn, "north gate").id == z.id      # case-insensitive
    assert zs.delete_zone(conn, z.id)
    assert zs.list_rules(conn) == []                                 # cascaded

def test_duplicate_name_rejected(conn):
    zs.create_zone(conn, Zone(name="Gate", polygon=SQ))
    with pytest.raises(ValueError): zs.create_zone(conn, Zone(name="gate", polygon=SQ))

def test_rule_validation():
    with pytest.raises(ValueError): ZoneRule(rule_type="loitering")
    with pytest.raises(ValueError): Schedule(start="22:00")
    with pytest.raises(ValueError): Schedule(start="25:00", end="05:00")

def test_overnight_schedule():
    s = Schedule(start="22:00", end="05:00")
    assert s.is_active(23 * 60, 0) and s.is_active(60, 0) and s.is_active(0, 0)
    assert not s.is_active(12 * 60, 0) and not s.is_active(5 * 60, 0)
    assert Schedule().is_active(720, 3)

def test_clarify_requires_question():
    with pytest.raises(ValueError): ZoneInstruction(action="clarify")
