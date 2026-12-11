import pytest
from vision import detector


class T(list):
    def tolist(self):
        return list(self)


class Boxes:
    xyxyn = T([[0.1, 0.1, 0.3, 0.6], [0.5, 0.5, 0.9, 0.9], [-0.1, 0.0, 1.2, 1.0], [0.4, 0.4, 0.5, 0.5]])
    cls = T([0.0, 2.0, 7.0, 16.0])                    # person, car, truck, dog (ignored)
    conf = T([0.91, 0.55, 0.40, 0.99])


class Res:
    boxes = Boxes()


def test_parse_results_filters_and_clips():
    d = detector.parse_results([Res()])
    assert [x.object_class for x in d] == ["person", "car", "truck"]
    assert d[0].confidence == 0.91 and d[0].bbox == (0.1, 0.1, 0.3, 0.6)
    assert d[2].bbox == (0.0, 0.0, 1.0, 1.0)             # clipped to the frame


def test_detect_objects_uses_injected_model():
    seen = {}
    def fake_model(path, conf, verbose):
        seen.update(path=path, conf=conf); return [Res()]
    out = detector.detect_objects("x.jpg", conf=0.5, model=fake_model)
    assert len(out) == 3 and seen == {"path": "x.jpg", "conf": 0.5}


def test_no_boxes():
    class R:
        boxes = None
    assert detector.parse_results([R()]) == []


def test_missing_ultralytics_gives_clear_error(monkeypatch):
    import builtins
    real = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", lambda n, *a, **k: (_ for _ in ()).throw(ImportError()) if n == "ultralytics" else real(n, *a, **k))
    detector._MODELS.clear()
    with pytest.raises(detector.DetectorUnavailable, match="requirements.txt"):
        detector.load_model("yolov8n.pt")


def test_real_yolo_if_installed():
    pytest.importorskip("ultralytics")
    pytest.skip("Real-model inference needs weights download; run manually: see README 'API/model-dependent tests'.")
