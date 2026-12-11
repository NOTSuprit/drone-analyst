import pytest
from conftest import make_video
from agent.graph import LiveAIUnavailable, run_pipeline, summarize
from config.settings import DEFAULTS
from ingestion.timeutil import fmt_hm
from schemas.models import Detection, Schedule, Zone, ZoneRule
from schemas.pipeline import VLMObjectAttr, VLMResult
from storage import db, store, zones as zs

BOX = (0.40, 0.30, 0.50, 0.60)


def fake_detector(path):
    return [Detection(object_class="person", confidence=0.9, bbox=BOX)]


def fake_vlm_factory(calls):
    def fn(path, dets):
        calls.append(path)
        return VLMResult(description="A person stands in the frame.", objects=[VLMObjectAttr(index=0, color="Red", activity="standing")])
    return fn


def test_live_ai_requires_credentials(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    p = make_video(tmp_path / "v.mp4")
    with pytest.raises(LiveAIUnavailable, match="OPENAI_API_KEY"):
        run_pipeline(db.connect(), video_path=str(p), out_dir=str(tmp_path / "o"))


def test_live_ai_pipeline_selective_vlm_and_timestamps(tmp_path):
    p = make_video(tmp_path / "v.mp4", seconds=10, fps=10)
    conn, calls = db.connect(), []
    res = run_pipeline(conn, video_path=str(p), out_dir=str(tmp_path / "o"), interval_s=1, video_start_ts=5_000.0,
                       detector_fn=fake_detector, vlm_fn=fake_vlm_factory(calls))
    n = store.stats(conn)["frames"]
    assert n == 10 and len(calls) == 1 < n                           # object set never changed -> one VLM call only
    fr = store.query_frames(conn)
    assert [f["ts"] for f in fr] == pytest.approx([5_000.0 + i for i in range(10)])
    assert fr[0]["description"].startswith("A person") and fr[1]["description"].startswith("[YOLO only]")
    assert fr[0]["source"] == "yolo+vlm" and fr[1]["source"] == "yolo"
    assert all(f["objects"][0]["attributes"].get("color") == "red" for f in fr)      # attribute memory across the track
    assert store.list_events(conn)[0]["frame_ids"].__len__() == 10                  # one event spanning all frames
    run = store.get_meta(conn, "run")
    assert run["source"] == "LIVE_AI" and run["vlm_calls"] == 1 and store.get_meta(conn, "summary")["source"] in ("template", "llm")


def test_summary_counts_actual_stored_alerts(tmp_path):
    p = make_video(tmp_path / "v.mp4", seconds=2, fps=2)
    conn = db.connect()
    run_pipeline(conn, video_path=str(p), out_dir=str(tmp_path / "o"), interval_s=1,
                 detector_fn=fake_detector, vlm_fn=fake_vlm_factory([]))
    conn.executemany("INSERT INTO alerts(alert_type,severity,ts,zone_name,description,frame_ids_json) VALUES(?,?,?,?,?,?)",
                     [("restricted_zone_entry", "high", 5000 + i, "Gate", "Person entered Gate", "[]") for i in range(3)])
    conn.commit()
    text, source = summarize(conn)
    assert source == "template" and "3 alert(s) triggered" in text and "No alerts triggered" not in text


def test_saved_zones_and_rules_are_used_by_analysis(tmp_path):
    p = make_video(tmp_path / "v.mp4", seconds=2, fps=2)
    conn = db.connect()
    zone = zs.create_zone(conn, Zone(name="Gate", polygon=[(.3, .2), (.6, .2), (.6, .8), (.3, .8)]))
    zs.add_rule(conn, zone.id, ZoneRule(rule_type="restricted_entry", object_classes=["person"],
                                        schedule=Schedule(), severity="high"))
    run_pipeline(conn, video_path=str(p), out_dir=str(tmp_path / "o"), interval_s=1,
                 detector_fn=fake_detector, vlm_fn=fake_vlm_factory([]))
    assert store.get_meta(conn, "run")["zones_configured"] == 1
    assert store.get_meta(conn, "run")["rules_configured"] == 1
    assert all(e["zone_name"] == "Gate" for e in store.list_events(conn))
    assert len([a for a in store.list_alerts(conn) if a["alert_type"] == "restricted_zone_entry"]) == 1


def test_vlm_cap_and_failure_degrade_gracefully(tmp_path):
    p = make_video(tmp_path / "v.mp4", seconds=10, fps=10)
    calls = []
    conn = db.connect()
    res = run_pipeline(conn, video_path=str(p), out_dir=str(tmp_path / "a"), interval_s=1, detector_fn=fake_detector,
                       vlm_fn=fake_vlm_factory(calls), cfg={"vlm_max_gap_s": 1, "max_vlm_calls": 3})
    assert len(calls) == 3 and any("cap" in w for w in res["warnings"])
    def boom(path, dets): raise RuntimeError("429 rate limit")
    conn2 = db.connect()
    res2 = run_pipeline(conn2, video_path=str(p), out_dir=str(tmp_path / "b"), interval_s=1, detector_fn=fake_detector, vlm_fn=boom)
    assert store.stats(conn2)["frames"] == 10 and any("disabled" in w for w in res2["warnings"])
    assert all(f["description"].startswith("[YOLO only]") for f in store.query_frames(conn2))


def test_zone_assignment_consistent_across_video_resolutions(tmp_path):
    """The same normalised polygon must give the same result for 320x180 and 640x360 sources."""
    zone = Zone(name="Door", polygon=[(0.3, 0.2), (0.6, 0.2), (0.6, 0.7), (0.3, 0.7)])
    out = []
    for size in [(320, 180), (640, 360)]:
        p = make_video(tmp_path / f"v{size[0]}.mp4", seconds=4, fps=10, size=size)
        conn = db.connect(); zs.create_zone(conn, zone)
        run_pipeline(conn, video_path=str(p), out_dir=str(tmp_path / f"o{size[0]}"), interval_s=1,
                     detector_fn=fake_detector, vlm_fn=fake_vlm_factory([]))
        out.append(([e["zone_name"] for e in store.list_events(conn)], store.stats(conn)["frames"]))
    assert out[0] == out[1] == (["Door"], 4)
