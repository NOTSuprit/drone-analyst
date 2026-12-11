"""Provider selection via plain functions. Only OpenAI is wired today; adding Gemini
means adding one entry to each dict below. No keys are ever hardcoded."""
import os
from config.settings import setting


class LLMConfigError(RuntimeError):
    pass


def _openai(model_env: str, default: str, temperature: float = 0.0):
    key = setting("OPENAI_API_KEY")
    if not key:
        raise LLMConfigError("OPENAI_API_KEY is not set. Set it before analyzing a video.")
    from langchain_openai import ChatOpenAI  # lazy: keeps cold start light
    return ChatOpenAI(model=os.getenv(model_env, default), temperature=temperature,
                      api_key=key, max_retries=3, timeout=60)


_TEXT = {"openai": lambda: _openai("OPENAI_TEXT_MODEL", "gpt-4o-mini")}
_VISION = {"openai": lambda: _openai("OPENAI_VISION_MODEL", "gpt-4o")}


def _select(table: dict, env_var: str):
    name = os.getenv(env_var, "openai").strip().lower()
    if name not in table:
        raise LLMConfigError(f"{env_var}={name!r} unsupported. Available: {sorted(table)}")
    return table[name]()


def pick_llm():
    """Text model (chat, NL zone parsing, summaries)."""
    return _select(_TEXT, "LLM_PROVIDER")


def pick_vision_llm():
    """Vision-capable model for frame descriptions."""
    return _select(_VISION, "VISION_PROVIDER")


def structured(llm, schema):
    """Same call for any provider: returns a runnable that yields a validated `schema`."""
    return llm.with_structured_output(schema)
