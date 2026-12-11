# Project Flow Diagram

The diagram follows the runtime paths implemented by the Streamlit app and LangGraph pipelines.

![Project flow diagram](project-flow.svg)

```mermaid
flowchart TB
  U[User] --> UI[Streamlit Dashboard]

  subgraph UI_PAGES["Dashboard pages"]
    UI --> OV[Overview]
    UI --> VA[Video Analysis]
    UI --> FE[Frame Explorer]
    UI --> ZR[Zones & Rules]
    UI --> AL[Security Alerts]
    UI --> EL[Event Logs]
    UI --> CH[Agent Chat]
  end

  subgraph VIDEO_PIPELINE["LangGraph video pipeline"]
    VA --> UP[Upload MP4 and configure sampling]
    UP --> ING[Ingest]
    ING --> META[Read video metadata]
    META --> EXT[OpenCV frame sampling]
    EXT --> DET[YOLOv8 detection]
    DET --> TRK[Track objects by centroid]
    TRK --> DES{First frame, object set change,<br/>or VLM gap reached?}
    DES -->|Yes and within call cap| VLM[OpenAI VLM description + attributes]
    DES -->|No or call cap reached| YOLO[YOLO-only observation]
    VLM --> ID[Identity merge]
    YOLO --> ID
    ID --> TEL[Correlate telemetry or generate fallback]
  end

  TEL --> DB[(SQLite source of truth)]
  EXT --> FR[Extracted JPG frames]
  FR --> DB

  subgraph STORAGE["Persistent and derived data"]
    DB --> TBL[frames, detections, telemetry]
    DB --> ZONES[zones and rules]
    TBL --> ANA[LangGraph analysis]
    ZONES --> ANA
    ANA --> EVT[Derive events]
    EVT --> RULE[Evaluate zone and telemetry rules]
    RULE --> ALERTS[Persist alerts]
    TBL --> IDX[Build optional Chroma index]
    IDX --> CHROMA[(ChromaDB semantic search)]
  end

  TBL --> SUM[Generate stored video summary]
  SUM --> DB

  ZR --> ZEDIT[Draw or edit polygon / configure rule]
  ZEDIT --> ZONES
  ZONES --> REA[Re-run analysis on stored data]
  REA --> EVT
  REA --> ALERTS

  CH --> QA{Zone command or question?}
  QA -->|Zone command| ZNL[Parse natural-language zone instruction]
  ZNL --> CONF{User confirms?}
  CONF -->|Yes| ZEDIT
  CONF -->|No| CH

  QA -->|Question| PLAN[LangGraph plan query]
  PLAN --> QUERY[Query SQLite and optional Chroma]
  QUERY --> ANSWER[Grounded answer]
  ANSWER --> CH
  ALERTS --> AL
  EVT --> EL
  TBL --> FE
  ALERTS --> OV
  EVT --> OV
  TBL --> OV
  ZONES --> OV
```
