"""Exercises the REAL langchain-openai client against a mock HTTP transport (no network, no key spend):
verifies the request we would send to OpenAI (image + schema) and that a response is parsed into VLMResult."""
import json
import cv2
import httpx
import numpy as np
from langchain_openai import ChatOpenAI
from schemas.models import Detection
from vision.vlm import apply_attributes, describe_frame

REPLY = {"description": "A blue pickup truck is parked.", "objects": [{"index": 0, "color": "blue", "make_model": "Ford F150", "activity": "parked"}]}


def test_vision_request_and_structured_response(tmp_path):
    seen = {}

    def handler(request: httpx.Request):
        seen["body"] = json.loads(request.content)
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "created": 0, "model": "gpt-4o",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(REPLY)}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    llm = ChatOpenAI(model="gpt-4o", api_key="sk-test", http_client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0)
    p = tmp_path / "f.jpg"; cv2.imwrite(str(p), np.zeros((360, 640, 3), np.uint8))
    dets = [Detection(object_class="truck", bbox=(.1, .2, .4, .6))]
    res = describe_frame(str(p), dets, llm)
    apply_attributes(dets, res)
    assert dets[0].attributes == {"color": "blue", "make_model": "Ford F150", "activity": "parked"}
    body = seen["body"]
    assert body["model"] == "gpt-4o" and seen["url"].endswith("/chat/completions")
    parts = body["messages"][0]["content"]
    assert any(x["type"] == "image_url" and x["image_url"]["url"].startswith("data:image/jpeg;base64,") for x in parts)
    assert "response_format" in body or "tools" in body                       # structured output was requested
