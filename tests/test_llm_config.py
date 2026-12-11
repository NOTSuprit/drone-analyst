import pytest
import llm_config as lc

def test_missing_key_is_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(lc.LLMConfigError, match="OPENAI_API_KEY"): lc.pick_llm()
    with pytest.raises(lc.LLMConfigError): lc.pick_vision_llm()

def test_unknown_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(lc.LLMConfigError, match="unsupported"): lc.pick_llm()

def test_models_configurable_and_independent(monkeypatch):
    seen = {}
    monkeypatch.setitem(lc._TEXT, "fake", lambda: seen.setdefault("t", "text-model"))
    monkeypatch.setitem(lc._VISION, "fake", lambda: seen.setdefault("v", "vision-model"))
    monkeypatch.setenv("LLM_PROVIDER", "fake"); monkeypatch.setenv("VISION_PROVIDER", "fake")
    assert lc.pick_llm() == "text-model" and lc.pick_vision_llm() == "vision-model"

def test_openai_defaults_and_env_override(monkeypatch):
    import langchain_openai
    got = []
    monkeypatch.setattr(langchain_openai, "ChatOpenAI", lambda **kw: got.append(kw) or kw)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_TEXT_MODEL", raising=False); monkeypatch.delenv("OPENAI_VISION_MODEL", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "openai"); monkeypatch.setenv("VISION_PROVIDER", "openai")
    assert lc.pick_llm()["model"] == "gpt-4o-mini" and lc.pick_vision_llm()["model"] == "gpt-4o"
    monkeypatch.setenv("OPENAI_VISION_MODEL", "gpt-4.1"); assert lc.pick_vision_llm()["model"] == "gpt-4.1"
