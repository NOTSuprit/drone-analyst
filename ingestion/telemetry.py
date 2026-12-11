import bisect
import csv
import io
import math
from typing import Optional
from schemas.models import Telemetry

WAYPOINTS = ["Dock", "Patrol-N", "Patrol-E", "Patrol-S", "Patrol-W"]
BASE_LAT, BASE_LON = 20.2961, 85.8245     # neutral fallback origin when no telemetry CSV is supplied


def generate_fallback_telemetry(timestamps: list[float], battery_start: float = 98.0, battery_end: float = 20.0) -> list[Telemetry]:
    """Deterministic fallback telemetry, one sample per timestamp (battery drains linearly)."""
    n = max(len(timestamps), 1)
    out = []
    for i, ts in enumerate(timestamps):
        ph = i / 7.0
        out.append(Telemetry(
            ts=ts, lat=round(BASE_LAT + 0.0004 * math.sin(ph), 6), lon=round(BASE_LON + 0.0004 * math.cos(ph), 6),
            altitude_m=round(40 + 3 * math.sin(ph / 2), 1), speed_mps=round(abs(1.5 * math.sin(ph)) , 2),
            battery_pct=round(battery_start - (battery_start - battery_end) * i / max(n - 1, 1), 1),
            heading_deg=float((i * 37) % 360), drone_zone=WAYPOINTS[i % len(WAYPOINTS)]))
    return out


def correlate(ts: float, telemetry: list[Telemetry], tolerance_s: float = 60) -> Optional[Telemetry]:
    """Nearest telemetry sample to `ts` (list sorted by ts); None if farther than tolerance."""
    if not telemetry:
        return None
    keys = [t.ts for t in telemetry]
    i = bisect.bisect_left(keys, ts)
    cands = [telemetry[j] for j in (i - 1, i) if 0 <= j < len(telemetry)]
    best = min(cands, key=lambda t: abs(t.ts - ts))
    return best if abs(best.ts - ts) <= tolerance_s else None


def load_telemetry_csv(data: bytes | str, start_epoch: float) -> list[Telemetry]:
    """CSV columns: t_seconds (from video start), lat, lon, altitude_m, speed_mps, battery_pct, heading_deg[, drone_zone]."""
    text = data.decode() if isinstance(data, bytes) else data
    rows = list(csv.DictReader(io.StringIO(text)))
    need = {"t_seconds", "lat", "lon", "altitude_m", "speed_mps", "battery_pct", "heading_deg"}
    if not rows or not need <= set(rows[0]):
        raise ValueError(f"Telemetry CSV must have columns: {sorted(need)}")
    out = [Telemetry(ts=start_epoch + float(r["t_seconds"]), lat=float(r["lat"]), lon=float(r["lon"]),
                     altitude_m=float(r["altitude_m"]), speed_mps=float(r["speed_mps"]),
                     battery_pct=float(r["battery_pct"]), heading_deg=float(r["heading_deg"]) % 360,
                     drone_zone=r.get("drone_zone") or None) for r in rows]
    return sorted(out, key=lambda t: t.ts)
