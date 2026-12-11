# Architecture

```mermaid
flowchart LR
  V[MP4 upload] --> X[OpenCV sampling<br/>timestamps preserved]
  X --> Y[YOLOv8n<br/>normalised detections]
  Y --> T[Tracker<br/>centroid + time gap]
  T --> G{Changed object set<br/>or 30 s elapsed?}
  G -- yes, under call cap --> L[OpenAI vision<br/>description + attributes]
  G -- no --> N[YOLO-only observation]
  L --> I[Identity merge<br/>attribute memory]
  N --> I
  I --> P[(SQLite<br/>frames, detections, telemetry)]
  P --> A[LangGraph analysis<br/>zones -> events -> alerts]
  Z[(zones + rules<br/>SQLite)] --> A
  A --> E[(events, alerts)]
  P --> C[(ChromaDB, optional)]
  E & P & C --> Q[LangGraph Q&A agent]
  Q --> D[Streamlit dashboard]
  E & P & C --> D
```

## Processing graph

`ingest -> detect -> track -> describe -> identity -> telemetry -> persist -> analyze -> index`

`agent/graph.py` keeps the pipeline deterministic and testable by accepting injected detector and VLM functions. In production those defaults load Ultralytics and OpenAI lazily. LangGraph owns the execution order; SQLite is the source of truth for stored observations and derived analysis.

## Key design decisions

- Zones use normalised 0–1 coordinates so a zone drawn on a preview works across video resolutions.
- YOLO runs on every sampled frame. OpenAI vision runs selectively when the object set changes, after the configured gap, and under the call cap.
- YOLO-only frames remain full observations: their detections and track IDs are persisted, while the UI labels them separately from frames enriched by OpenAI vision.
- Tracking is a lightweight normalized-centroid tracker. It handles ordinary frame-to-frame motion, but occlusion, crossings, abrupt camera motion, missing boxes, and class changes can still split one person into multiple IDs. Restricted-zone alerts apply a short cooldown to suppress duplicate alerts from such fragmented events.
- Events and alerts are derived from stored observations. Editing a zone or rule re-analyzes SQLite data without a new video or API call.
- The Q&A agent answers from SQLite/Chroma query results and falls back to deterministic formatting when no text-model key is available.
- The default database is per-session in-memory SQLite; `DB_PATH` enables persistence.
