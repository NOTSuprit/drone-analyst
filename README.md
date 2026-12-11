# Drone Security Analyst

An uploaded-video security analyst: upload an MP4, run the LIVE_AI pipeline, then inspect frames, events, alerts, zones and agent answers in the Streamlit dashboard.

## Workflow

1. Open **Video Analysis**.
2. Upload an MP4 and choose sampling/call-limit settings.
3. Click **Analyze video**.
4. Review the stored results in Overview, Frame Explorer, Event Logs, Security Alerts, Zones & Rules and Agent Chat.

For a visual overview of the processing, storage, alert, zone and chat flows, see [Project flow diagram](docs/project-flow.md).

The pipeline uses OpenCV for frame sampling, YOLO for object detection, OpenAI vision for selective frame descriptions and attributes, LangGraph for orchestration, and SQLite for frames, detections, telemetry, events and alerts. ChromaDB is optional; keyword search remains available when it is not installed.

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
export OPENAI_API_KEY=your-key
streamlit run app.py
```

The app starts with an empty database and opens on **Video Analysis**. If `OPENAI_API_KEY` or `ultralytics` is missing, the page displays the exact setup instructions and does not crash.

Set `DB_PATH` to a SQLite file for persistence. Without it, each browser session uses an isolated in-memory database. Uploads and extracted frames are stored under `data/runs/`.

## Dashboard

- **Overview**: frame, event, alert, zone and telemetry counts plus the stored summary.
- **Video Analysis**: upload and analyze an MP4.
- **Frame Explorer**: filter and inspect stored frames and detections.
- **Zones & Rules**: draw zones and configure temporal security rules; changes re-analyze stored data without reprocessing video.
- **Security Alerts** and **Event Logs**: inspect derived results.
- **Agent Chat**: ask grounded questions about the stored SQLite/Chroma results or describe zone changes for confirmation.

## Tests

```bash
pytest -q
```

The suite uses temporary videos and injected detector/VLM functions for deterministic tests. A real YOLO model download and real OpenAI request are not required for the test suite.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository. Keep `.env` local; it is ignored and must never be committed.
2. Go to [share.streamlit.io](https://share.streamlit.io), choose **Create app**, then select the repository, branch and `app.py` entrypoint.
3. In **Advanced settings → Secrets**, add:

   ```toml
   OPENAI_API_KEY = "your-openai-key"
   ```

4. Deploy. Community Cloud installs the pinned dependencies from `requirements.txt` and serves the app from an `*.streamlit.app` URL.

The deployed app uses per-session in-memory SQLite unless you explicitly configure a database path. Uploaded videos and extracted frames are ephemeral on Community Cloud, so use the app for analysis sessions rather than long-term archival storage.
