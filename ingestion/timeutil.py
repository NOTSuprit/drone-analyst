"""Timestamps are epoch seconds interpreted as property-local wall-clock time (naive)."""
from datetime import datetime, timezone, timedelta


def to_dt(ts: float) -> datetime:
    return datetime(1970, 1, 1) + timedelta(seconds=ts)


def from_dt(dt: datetime) -> float:
    return (dt - datetime(1970, 1, 1)).total_seconds()


def fmt_hms(ts: float) -> str:
    return to_dt(ts).strftime("%H:%M:%S")


def fmt_hm(ts: float) -> str:
    return to_dt(ts).strftime("%H:%M")


def fmt_full(ts: float) -> str:
    return to_dt(ts).strftime("%Y-%m-%d %H:%M:%S")


def minute_and_weekday(ts: float):
    d = to_dt(ts)
    return d.hour * 60 + d.minute, d.weekday()


def parse_hhmm(s: str) -> int:
    h, m = s.strip().split(":")[:2]
    return int(h) * 60 + int(m)
