import pytest

from src.llm import call_llm, extract_json


def test_extract_json_plain():
    assert extract_json('{"status": "entailed"}')["status"] == "entailed"


def test_extract_json_fenced():
    txt = 'Вот ответ:\n```json\n{"status": "entailed"}\n```\nГотово.'
    assert extract_json(txt)["status"] == "entailed"


def test_extract_json_invalid_returns_none():
    assert extract_json("не json вовсе") is None


def test_llm_unavailable(monkeypatch):
    """Если провайдер недоступен — возвращается insufficient с объяснением."""
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5-3b-local")
    r = call_llm("q", "ctx", question_id="Q01", allowed_ids={"C01"}, max_retries=0)
    assert r.status == "insufficient"
    assert "LLM" in r.explanation or r.error