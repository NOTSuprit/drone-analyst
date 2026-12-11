import pytest
from conftest import make_video
from agent.graph import run_pipeline
from schemas.models import Detection, Zone
from schemas.pipeline import VLMResult
from storage import db, store, zones as zs


def detector(path):
    return [Detection(object_class="truck", confidence=.9, bbox=(.2, .2, .5, .7))]


@pytest.fixture(scope="module")
def live_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("live-run")
    conn = db.connect()
    video = make_video(root / "v.mp4", seconds=4, fps=4)
    run_pipeline(conn, video_path=str(video), out_dir=str(root / "run"), interval_s=1, detector_fn=detector,
                 vlm_fn=lambda path, detections: VLMResult(description="Truck in frame", objects=[]))
    return conn


def test_stats_and_indexed_frame_fields(live_run):
    s = store.stats(live_run)
    assert s["frames"] == 4 and s["telemetry"] == 4 and s["zones"] == 0
    f = store.query_frames(live_run, limit=1)[0]
    assert {"frame_id", "ts", "description", "objects", "event_id", "image_path"} <= set(f) and f["event_id"]
    assert f["image_path"] and f["telemetry_ts"] is not None


def test_query_by_object_and_text(live_run):
    assert len(store.query_frames(live_run, "truck")) == 4
    assert len(store.query_frames(live_run, "vehicle")) == 4
    assert len(store.query_frames(live_run, text="truck")) == 4


def test_telemetry_correlation_per_frame(live_run):
    f = store.query_frames(live_run, limit=1)[0]
    t = store.frame_telemetry(live_run, f)
    assert t["ts"] == f["ts"] and 0 <= t["battery_pct"] <= 100


def test_editing_zones_reanalyses_without_reprocessing(live_run):
    zone = zs.create_zone(live_run, Zone(name="Door", polygon=[(.1, .1), (.6, .1), (.6, .8), (.1, .8)]))
    store.analyze(live_run)
    assert all(e["zone_name"] == "Door" for e in store.list_events(live_run))
    zs.delete_zone(live_run, zone.id)
    store.analyze(live_run)
    assert store.stats(live_run)["events"] > 0 and all(e["zone_name"] is None for e in store.list_events(live_run))
