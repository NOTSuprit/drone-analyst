import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS zones(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL UNIQUE COLLATE NOCASE,
  polygon_json TEXT NOT NULL, ref_width INTEGER, ref_height INTEGER,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS zone_rules(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  zone_id INTEGER NOT NULL REFERENCES zones(id) ON DELETE CASCADE,
  rule_json TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS frames(
  frame_id TEXT PRIMARY KEY, ts REAL NOT NULL, description TEXT,
  objects_json TEXT, event_id INTEGER, image_path TEXT, source TEXT, telemetry_ts REAL);
CREATE INDEX IF NOT EXISTS idx_frames_ts ON frames(ts);
CREATE TABLE IF NOT EXISTS frame_objects(
  frame_id TEXT NOT NULL REFERENCES frames(frame_id) ON DELETE CASCADE,
  object_class TEXT NOT NULL, track_id TEXT, zone_name TEXT);
CREATE INDEX IF NOT EXISTS idx_fo_class ON frame_objects(object_class);
CREATE TABLE IF NOT EXISTS telemetry(
  ts REAL PRIMARY KEY, lat REAL, lon REAL, altitude_m REAL, speed_mps REAL,
  battery_pct REAL, heading_deg REAL, drone_zone TEXT);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, object_class TEXT, track_id TEXT,
  zone_name TEXT, start_ts REAL, end_ts REAL, summary TEXT, label TEXT,
  frame_ids_json TEXT, frame_ts_json TEXT);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, alert_type TEXT, severity TEXT, ts REAL,
  zone_name TEXT, description TEXT, frame_ids_json TEXT);
"""


def connect(path: str = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn
