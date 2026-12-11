import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pytest
from datetime import datetime
from ingestion.timeutil import from_dt
from schemas.models import Detection, Observation, Zone, ZoneRule, Schedule
from vision.geometry import zones_for_bbox


def make_video(path, seconds=10, fps=10, size=(320, 180)):
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened(), "mp4v writer unavailable"
    for i in range(seconds * fps):
        f = np.full((h, w, 3), 40, np.uint8)
        cv2.rectangle(f, (10 + i, 60), (50 + i, 120), (0, 200, 255), -1)
        vw.write(f)
    vw.release()
    return path


def at(h, m, s=0, day=0):
    return from_dt(datetime(2026, 12, 8 + day, h, m, s))


GATE_ZONE = Zone(id=1, name="Main Gate", polygon=[(.05, .35), (.30, .35), (.30, .70), (.05, .70)])
GATE_POS = (0.15, 0.60)


def obs_series(start_ts, n, step=30, pos=GATE_POS, cls="person", tid="person-1", attrs=None, zones=(GATE_ZONE,), prefix="o"):
    out = []
    for i in range(n):
        x, y = pos
        d = Detection(object_class=cls, bbox=(x - .015, y - .1, x + .015, y), track_id=tid, attributes=dict(attrs or {}))
        d.zone_names = zones_for_bbox(d.bbox, list(zones))
        out.append(Observation(frame_id=f"{prefix}{tid}-{i}", ts=start_ts + i * step, description="t", detections=[d], source="yolo+vlm"))
    return out


def loiter_rule(dwell=180, sched=Schedule(start="22:00", end="05:00")):
    return ZoneRule(rule_type="loitering", object_classes=["person"], dwell_seconds=dwell, schedule=sched, severity="high", zone_id=1)
