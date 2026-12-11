"""YOLO object detection (ultralytics, lazily imported). LIVE_AI only."""
from schemas.models import Detection

COCO_MAP = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
_MODELS: dict = {}


class DetectorUnavailable(RuntimeError):
    pass


def load_model(name: str = "yolov8n.pt"):
    if name not in _MODELS:
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise DetectorUnavailable("ultralytics is not installed. `pip install -r requirements.txt` to analyze videos.") from e
        _MODELS[name] = YOLO(name)
    return _MODELS[name]


def parse_results(results) -> list[Detection]:
    """Convert an ultralytics Results object (or sequence) to validated Detections with normalised boxes."""
    r = results[0] if isinstance(results, (list, tuple)) else results
    out = []
    boxes = r.boxes
    if boxes is None:
        return out
    for xyxyn, cls, conf in zip(boxes.xyxyn.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
        name = COCO_MAP.get(int(cls))
        if name is None:
            continue                        # ignore classes irrelevant to property security
        x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in xyxyn)
        out.append(Detection(object_class=name, confidence=round(float(conf), 3), bbox=(x1, y1, x2, y2)))
    return out


def detect_objects(image_path: str, conf: float = 0.35, model_name: str = "yolov8n.pt", model=None) -> list[Detection]:
    model = model or load_model(model_name)
    return parse_results(model(str(image_path), conf=conf, verbose=False))
