import pytest
from conftest import make_video
from agent.graph import run_pipeline
from schemas.models import Detection
from schemas.pipeline import VLMResult
from storage import db, store, vector

pytestmark = pytest.mark.skipif(not vector.available(), reason="chromadb not installed")


def detector(path):
    return [Detection(object_class="truck", confidence=.9, bbox=(.2, .2, .5, .7),
                      attributes={"color": "blue", "make_model": "Ford F150"})]


def vlm(path, detections):
    return VLMResult(description="Blue Ford truck in the frame.", objects=[])


def run_video(conn, tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    video = make_video(tmp_path / "v.mp4", seconds=2, fps=2)
    run_pipeline(conn, video_path=str(video), out_dir=str(tmp_path / "run"), interval_s=1,
                 detector_fn=detector, vlm_fn=vlm)


def test_semantic_index_and_search(tmp_path):
    c = db.connect(); run_video(c, tmp_path)
    assert store.get_meta(c, "chroma")["indexed"] == 2
    ids = vector.search(store.namespace(c), "blue Ford truck", 5)
    assert ids and all(any(o["object_class"] == "truck" for o in store.get_frame(c, i)["objects"]) for i in ids)


def test_sessions_are_isolated(tmp_path):
    a, b = db.connect(), db.connect()
    run_video(a, tmp_path / "a"); run_video(b, tmp_path / "b")
    assert store.namespace(a) != store.namespace(b)
    assert vector.search(store.namespace(a), "truck", 3)


def test_pipeline_survives_chroma_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(vector, "available", lambda: False)
    c = db.connect(); run_video(c, tmp_path)
    assert store.stats(c)["frames"] == 2 and store.get_meta(c, "chroma")["available"] is False
    assert vector.search("x", "truck") == []
