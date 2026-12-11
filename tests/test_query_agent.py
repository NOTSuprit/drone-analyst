import pytest
from agent.graph import run_pipeline
from agent.query import ask
from storage import db


@pytest.fixture(scope="module")
def conn():
    return db.connect()


def test_empty_database_explains_missing_events(conn):
    r = ask(conn, "Show all truck events")
    assert r["plan"].intent == "frames_by_object" and r["plan"].object_class == "truck" and "No matching events" in r["answer"]


def test_objects_in_video(conn):
    r = ask(conn, "What objects were in the video?")
    assert r["plan"].intent == "objects_summary" and "No objects" in r["answer"]


def test_time_window(conn):
    r = ask(conn, "What happened between 12:00 and 12:10?")
    assert r["plan"].intent == "frames_by_time" and "No frames" in r["answer"]


def test_unstructured_search_is_safe_on_empty_database(conn):
    r = ask(conn, "Show activity near the main gate")
    assert r["plan"].intent == "search" and "couldn't map" in r["answer"]


def test_people_frames_alerts_and_telemetry(conn):
    assert ask(conn, "Find frames containing people")["plan"].object_class == "person"
    a = ask(conn, "any alerts tonight?")
    assert "No alerts" in a["answer"]
    assert "No telemetry" in ask(conn, "how is the drone battery")["answer"]


def test_summary_and_fallback_search(conn):
    assert "No video" in ask(conn, "summarise the video")["answer"]
    assert ask(conn, "zzzz qqqq")["answered_by"] == "rule-based (no LLM)"


def test_answers_come_from_data_not_invention():
    empty = db.connect()
    assert "No objects" in ask(empty, "what objects were in the video?")["answer"]
    assert "No alerts" in ask(empty, "list alerts")["answer"]


