import cv2
import numpy as np
from schemas.models import Detection
from schemas.pipeline import VLMObjectAttr, VLMResult
from vision.vlm import apply_attributes, describe_frame, encode_image


class FakeLLM:
    def __init__(self, result):
        self.result, self.messages = result, None

    def with_structured_output(self, schema):
        assert schema is VLMResult
        outer = self
        class R:
            def invoke(self, msgs):
                outer.messages = msgs; return outer.result
        return R()


def img(tmp_path):
    p = tmp_path / "a.jpg"; cv2.imwrite(str(p), np.zeros((900, 1600, 3), np.uint8)); return str(p)


def test_image_downscaled_and_encoded(tmp_path):
    assert encode_image(img(tmp_path)).startswith("data:image/jpeg;base64,")


def test_describe_frame_sends_image_and_detections(tmp_path):
    dets = [Detection(object_class="truck", bbox=(.1, .1, .3, .3))]
    llm = FakeLLM(VLMResult(description="A truck.", objects=[VLMObjectAttr(index=0, color="Blue", make_model="Ford F150")]))
    res = describe_frame(img(tmp_path), dets, llm)
    content = llm.messages[0].content
    assert content[1]["type"] == "image_url" and "0: truck" in content[0]["text"]
    assert "Do not invent" in content[0]["text"]
    apply_attributes(dets, res)
    assert dets[0].attributes == {"color": "blue", "make_model": "Ford F150"}


def test_attributes_ignore_bad_index_and_unknown():
    dets = [Detection(object_class="car")]
    apply_attributes(dets, VLMResult(description="x", objects=[VLMObjectAttr(index=5, color="red"),
                                                               VLMObjectAttr(index=0, color="unknown", make_model="null")]))
    assert dets[0].attributes == {}


def test_vlm_schema_cannot_carry_telemetry_or_coordinates():
    fields = set(VLMResult.model_fields) | set(VLMObjectAttr.model_fields)
    assert not fields & {"lat", "lon", "latitude", "longitude", "altitude_m", "battery_pct", "bbox", "ts"}
