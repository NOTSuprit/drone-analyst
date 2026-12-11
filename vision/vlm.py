"""Vision-language frame description. Returns text + visual attributes only: the model is never asked for
(and the schema cannot hold) coordinates, GPS or telemetry."""
import base64
import cv2
from schemas.models import Detection
from schemas.pipeline import VLMResult
from llm_config import pick_vision_llm, structured

PROMPT = """You are a security analyst looking at one frame from a drone monitoring a fixed property.
YOLO already found these objects (index, class, normalised bbox x1,y1,x2,y2):
{objs}
Write 1-2 factual sentences describing what is visible and what the objects are doing.
For each indexed object give visible colour, make/model ONLY if clearly recognisable, and a short activity.
Do not invent objects, GPS coordinates, times or telemetry. Use null when unsure."""


def encode_image(path: str, max_side: int = 768) -> str:
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def describe_frame(image_path: str, detections: list[Detection], llm=None) -> VLMResult:
    from langchain_core.messages import HumanMessage
    llm = llm or pick_vision_llm()
    objs = "\n".join(f"{i}: {d.object_class} {[round(v, 2) for v in d.bbox] if d.bbox else ''}" for i, d in enumerate(detections)) or "(none)"
    msg = HumanMessage(content=[{"type": "text", "text": PROMPT.format(objs=objs)},
                                {"type": "image_url", "image_url": {"url": encode_image(image_path), "detail": "low"}}])
    res = structured(llm, VLMResult).invoke([msg])
    return res if isinstance(res, VLMResult) else VLMResult(**res)


def apply_attributes(detections: list[Detection], res: VLMResult) -> None:
    for o in res.objects:
        if 0 <= o.index < len(detections):
            for k in ("color", "make_model", "activity"):
                v = getattr(o, k)
                if v and str(v).strip().lower() not in ("null", "none", "unknown"):
                    detections[o.index].attributes[k] = str(v).strip().lower() if k == "color" else str(v).strip()
