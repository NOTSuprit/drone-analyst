"""Pydantic models shared by every module. Zone polygons are stored in NORMALISED
coordinates (0..1 of frame width/height) so they survive video resizing."""
from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

ObjectClass = Literal["person", "car", "truck", "motorcycle", "bus", "bicycle", "other"]
RuleType = Literal["loitering", "restricted_entry", "repeat_entry", "activity_in_schedule"]
Severity = Literal["low", "medium", "high", "critical"]


def _hhmm_to_min(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


class Schedule(BaseModel):
    """Active window in local time. start/end None = always active.
    Overnight windows (22:00-05:00) wrap past midnight."""
    start: Optional[str] = None
    end: Optional[str] = None
    days: list[int] = Field(default_factory=lambda: list(range(7)))  # 0=Mon

    @field_validator("start", "end")
    @classmethod
    def _fmt(cls, v):
        if v is None:
            return v
        try:
            h, m = v.split(":")
            assert 0 <= int(h) <= 23 and 0 <= int(m) <= 59
        except Exception:
            raise ValueError("time must be HH:MM (24h)")
        return f"{int(h):02d}:{int(m):02d}"

    @model_validator(mode="after")
    def _both_or_neither(self):
        if (self.start is None) != (self.end is None):
            raise ValueError("set both start and end, or neither")
        if not self.days or any(d < 0 or d > 6 for d in self.days):
            raise ValueError("days must be integers 0-6")
        return self

    def is_active(self, minute_of_day: int, weekday: int) -> bool:
        if weekday not in self.days:
            return False
        if self.start is None:
            return True
        s, e = _hhmm_to_min(self.start), _hhmm_to_min(self.end)
        if s == e:
            return True
        return s <= minute_of_day < e if s < e else (minute_of_day >= s or minute_of_day < e)


class Zone(BaseModel):
    id: Optional[int] = None
    name: str = Field(min_length=1, max_length=60)
    polygon: list[tuple[float, float]]          # normalised (x, y), >= 3 points
    ref_width: Optional[int] = None             # frame size the user drew on (audit only)
    ref_height: Optional[int] = None

    @field_validator("name")
    @classmethod
    def _strip(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("zone name cannot be blank")
        return v

    @field_validator("polygon")
    @classmethod
    def _valid_poly(cls, pts):
        if len(pts) < 3:
            raise ValueError("polygon needs at least 3 points")
        for x, y in pts:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError("polygon points must be normalised to 0..1")
        area = 0.0
        for i, (x1, y1) in enumerate(pts):
            x2, y2 = pts[(i + 1) % len(pts)]
            area += x1 * y2 - x2 * y1
        if abs(area) / 2 < 1e-4:
            raise ValueError("polygon area is too small or degenerate")
        return pts


class ZoneRule(BaseModel):
    id: Optional[int] = None
    zone_id: Optional[int] = None
    rule_type: RuleType
    object_classes: list[ObjectClass] = Field(default_factory=lambda: ["person"])
    dwell_seconds: Optional[int] = Field(default=None, gt=0)   # loitering
    max_entries: Optional[int] = Field(default=None, gt=0)     # repeat_entry
    schedule: Schedule = Field(default_factory=Schedule)
    severity: Severity = "medium"
    enabled: bool = True

    @model_validator(mode="after")
    def _params(self):
        if self.rule_type == "loitering" and self.dwell_seconds is None:
            raise ValueError("loitering rule requires dwell_seconds")
        if self.rule_type == "repeat_entry" and self.max_entries is None:
            raise ValueError("repeat_entry rule requires max_entries")
        return self


class Telemetry(BaseModel):
    ts: float                       # seconds from video start or supplied video start time
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    altitude_m: float
    speed_mps: float = Field(ge=0)
    battery_pct: float = Field(ge=0, le=100)
    heading_deg: float = Field(ge=0, lt=360)
    drone_zone: Optional[str] = None


class Detection(BaseModel):
    object_class: ObjectClass
    confidence: Optional[float] = Field(default=None, ge=0, le=1)
    bbox: Optional[tuple[float, float, float, float]] = None   # normalised x1,y1,x2,y2
    track_id: Optional[str] = None
    attributes: dict[str, str] = Field(default_factory=dict)   # e.g. colour, make
    zone_names: list[str] = Field(default_factory=list)


class Observation(BaseModel):
    frame_id: str
    ts: float
    description: str
    detections: list[Detection] = Field(default_factory=list)
    source: Literal["yolo", "yolo+vlm"]
    image_path: Optional[str] = None


class Alert(BaseModel):
    alert_type: str
    severity: Severity
    ts: float
    zone_name: Optional[str] = None
    description: str
    frame_ids: list[str] = Field(default_factory=list)


class ZoneInstruction(BaseModel):
    """Structured result of parsing a natural-language zone command."""
    action: Literal["create_zone", "update_rule", "delete_zone", "delete_rule", "clarify"]
    zone_name: Optional[str] = None
    polygon: Optional[list[tuple[float, float]]] = None
    rule: Optional[ZoneRule] = None
    clarification_question: Optional[str] = None

    @model_validator(mode="after")
    def _clarify_needs_question(self):
        if self.action == "clarify" and not self.clarification_question:
            raise ValueError("clarify requires a question")
        return self
