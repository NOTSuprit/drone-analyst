from conftest import GATE_ZONE, at, obs_series
from agent.events import build_events, det_label, event_log_line
from agent.tracker import assign_tracks, merge_tracks_by_identity, new_tracker
from schemas.models import Detection, Observation
from storage import db, store, zones as zs


def D(cls, x, y):
    return Detection(object_class=cls, bbox=(x - .02, y - .08, x + .02, y))


def test_track_continuity_and_new_ids():
    st = new_tracker()
    a = assign_tracks(st, [D("person", .2, .6)], 0)[0].track_id
    b = assign_tracks(st, [D("person", .22, .6)], 30)[0].track_id
    c = assign_tracks(st, [D("person", .9, .2)], 60)[0].track_id        # far away -> new track
    d = assign_tracks(st, [D("truck", .22, .6)], 90)[0].track_id        # other class -> new track
    assert a == b and c != a and d.startswith("truck-")


def test_person_track_survives_normalized_bbox_jitter():
    st = new_tracker()
    a = assign_tracks(st, [D("person", .20, .6)], 0)[0].track_id
    b = assign_tracks(st, [D("person", .37, .6)], 1)[0].track_id
    assert a == b


def test_track_expires_after_gap():
    st = new_tracker()
    a = assign_tracks(st, [D("person", .2, .6)], 0, 120)[0].track_id
    b = assign_tracks(st, [D("person", .2, .6)], 500, 120)[0].track_id
    assert a != b


def test_identity_merge_same_vehicle_across_visits():
    attrs = {"color": "blue", "make_model": "Ford F150"}
    o = obs_series(at(12, 0), 1, cls="truck", tid="truck-1", attrs=attrs, zones=()) + \
        obs_series(at(15, 30), 1, cls="truck", tid="truck-2", attrs=attrs, zones=(), prefix="b")
    remap = merge_tracks_by_identity(o)
    assert remap == {"truck-2": "truck-1"} and {d.track_id for x in o for d in x.detections} == {"truck-1"}


def test_events_split_on_gap_and_aggregate_frames():
    o = obs_series(at(12, 0), 3) + obs_series(at(12, 10), 2, prefix="b")
    ev = build_events(o, gap_s=90)
    assert [len(e.frame_ids) for e in ev] == [3, 2]
    assert ev[0].end_ts - ev[0].start_ts == 60 and ev[0].zone_name == "Main Gate"


def test_no_zones_still_logs_events():
    ev = build_events(obs_series(at(12, 0), 3, zones=()))
    assert len(ev) == 1 and ev[0].zone_name is None and "monitored area" in event_log_line(ev[0])


def test_label_formats():
    assert det_label("truck", {"color": "blue", "make_model": "Ford F150"}) == "Blue Ford F150"
    assert det_label("person", {"color": "black"}) == "Person (black clothing)"
    assert det_label("car", {}) == "Car"
