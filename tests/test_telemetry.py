import pytest
from ingestion.telemetry import correlate, generate_fallback_telemetry, load_telemetry_csv


def test_fallback_telemetry_is_deterministic_and_valid():
    a, b = generate_fallback_telemetry([0, 30, 60]), generate_fallback_telemetry([0, 30, 60])
    assert a == b and a[0].battery_pct == 98.0 and a[-1].battery_pct == 20.0
    assert all(0 <= t.heading_deg < 360 and t.drone_zone for t in a)


def test_correlate_nearest_and_tolerance():
    tel = generate_fallback_telemetry([0, 100, 200])
    assert correlate(40, tel).ts == 0 and correlate(60, tel).ts == 100
    assert correlate(1000, tel, tolerance_s=60) is None and correlate(5, []) is None


def test_csv_loading_and_errors():
    csv = "t_seconds,lat,lon,altitude_m,speed_mps,battery_pct,heading_deg\n0,20.1,85.1,40,1,90,370\n10,20.1,85.1,41,1,89,10\n"
    t = load_telemetry_csv(csv, 1000.0)
    assert [x.ts for x in t] == [1000.0, 1010.0] and t[0].heading_deg == 10
    with pytest.raises(ValueError):
        load_telemetry_csv("a,b\n1,2\n", 0)
