"""Models for pipeline outputs and LLM structured outputs."""
from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field

RegionName = Literal[
    "left half", "right half", "top half", "bottom half",
    "top-left quarter", "top-right quarter", "bottom-left quarter", "bottom-right quarter",
    "left third", "middle third", "right third", "top third", "centre third", "bottom third",
    "centre", "whole frame"]


class EventRecord(BaseModel):
    id: Optional[int] = None
    object_class: str
    track_id: Optional[str] = None
    label: str
    zone_name: Optional[str] = None
    start_ts: float
    end_ts: float
    frame_ids: list[str] = Field(default_factory=list)
    frame_ts: list[float] = Field(default_factory=list)
    summary: str = ""


class VLMObjectAttr(BaseModel):
    """Visual attributes for one detection, referenced by index. No coordinates/telemetry allowed."""
    index: int
    color: Optional[str] = None
    make_model: Optional[str] = None
    activity: Optional[str] = None


class VLMResult(BaseModel):
    description: str
    objects: list[VLMObjectAttr] = Field(default_factory=list)


class QueryPlan(BaseModel):
    intent: Literal["objects_summary", "frames_by_object", "frames_by_time", "alerts",
                    "zone_activity", "telemetry", "video_summary", "search", "unknown"]
    object_class: Optional[str] = None      # person|car|truck|motorcycle|bus|bicycle|vehicle
    zone: Optional[str] = None
    start_time: Optional[str] = None        # HH:MM
    end_time: Optional[str] = None
    text: Optional[str] = None


class NLZoneParse(BaseModel):
    action: Literal["create_zone", "update_rule", "delete_zone", "clarify"]
    zone_name: Optional[str] = None
    region: Optional[RegionName] = Field(default=None, description="Only if the user named one of these frame regions")
    rule_type: Optional[Literal["loitering", "restricted_entry", "repeat_entry", "activity_in_schedule"]] = None
    object_classes: list[str] = Field(default_factory=list)
    dwell_seconds: Optional[int] = None
    max_entries: Optional[int] = None
    schedule_start: Optional[str] = None
    schedule_end: Optional[str] = None
    severity: Optional[Literal["low", "medium", "high", "critical"]] = None
    clarification_question: Optional[str] = None
