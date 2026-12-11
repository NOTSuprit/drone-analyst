import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["Overview", "Video Analysis", "Event Logs", "Security Alerts", "Frame Explorer", "Zones & Rules", "Agent Chat"]


@pytest.fixture
def app(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False); monkeypatch.setenv("DB_PATH", "")
    return AppTest.from_file(str(__import__("pathlib").Path(__file__).resolve().parents[1] / "app.py"), default_timeout=90).run()


def test_launches_empty_and_all_pages_render_without_keys(app):
    assert not app.exception
    assert any("No video analyzed" in m.value for m in app.info)
    for p in PAGES:
        app.sidebar.radio[0].set_value(p).run()
        assert not app.exception, (p, [e.value for e in app.exception])


def test_video_page_guides_upload_and_reports_missing_dependencies(app):
    app.sidebar.radio[0].set_value("Video Analysis").run()
    assert any("OPENAI_API_KEY" in e.value or "ultralytics" in e.value for e in app.error)


def test_chat_zone_confirmation_flow_still_works_without_video(app):
    app.sidebar.radio[0].set_value("Agent Chat").run()
    app.chat_input[0].set_value("mark the area near the red car as restricted").run()
    assert "draw" in app.session_state["chat"][-1]["text"].lower() and "pending_zone" not in app.session_state
    app.chat_input[0].set_value("restrict the top-right quarter at night called Roof Edge").run()
    assert app.session_state["pending_zone"].zone_name == "Roof Edge"
    next(b for b in app.button if b.label == "Confirm").click().run()
    from storage import zones as zs
    assert any(z.name == "Roof Edge" for z in zs.list_zones(app.session_state["conn"]))


