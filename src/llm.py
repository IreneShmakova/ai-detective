"""Обёртка над LLM (Ollama / Groq / OpenAI) с валидацией ответа.

Поддерживает локальную GGUF-модель через Ollama (OpenAI-совместимый API).
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from .schemas import ModelAnswer

load_dotenv()

PROMPT_PATH = os.path.join(os.path.dirname(__file__), "prompts", "system_prompt.txt")


def load_system_prompt(path: str = PROMPT_PATH) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def _build_client() -> tuple[OpenAI, str, str, float]:
    """Возвращает (client, model, provider, timeout)."""
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    timeout = float(os.getenv("LLM_TIMEOUT_S", "120"))

    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        model = os.getenv("OLLAMA_MODEL", "qwen2.5-3b-local")
        return OpenAI(base_url=base_url, api_key="ollama", timeout=timeout), model, provider, timeout

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY не задан")
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        return OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key, timeout=timeout), model, provider, timeout

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY не задан")
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return OpenAI(api_key=api_key, timeout=timeout), model, provider, timeout

    raise RuntimeError(f"Неизвестный LLM_PROVIDER: {provider}")


def extract_json(text: str) -> dict | None:
    if text is None:
        return None
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    start = text.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
    return None


@dataclass
class LLMResult:
    question_id: str
    status: str
    answer: str | None
    evidence_ids: list[str] = field(default_factory=list)
    counterevidence_ids: list[str] = field(default_factory=list)
    confidence: float = 0.0
    explanation: str = ""
    raw_response: str = ""
    tokens_prompt: int = 0
    tokens_completion: int = 0
    elapsed_s: float = 0.0
    valid_json: bool = False
    pydantic_ok: bool = False
    evidence_in_context: bool = False
    error: str = ""
    model: str = ""
    temperature: float = 0.0


def call_llm(
    question: str,
    context: str,
    question_id: str = "",
    allowed_ids: set[str] | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_retries: int = 1,
) -> LLMResult:
    """Один вызов LLM + валидация. При ошибке JSON/Pydantic — 1 ретрай."""
    try:
        client, default_model, provider, _timeout = _build_client()
    except Exception as e:
        return LLMResult(
            question_id=question_id, status="insufficient", answer=None,
            confidence=0.0, explanation=f"LLM недоступна: {e}", error=str(e),
        )

    model = model or default_model
    if temperature is None:
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.0"))
    max_tokens = int(os.getenv("LLM_MAX_TOKENS", "512"))

    template = load_system_prompt()
    prompt = template.replace("{question}", question).replace("{context}", context)

    last_err = ""
    for attempt in range(max_retries + 1):
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                # seed фиксируем для воспроизводимости (Ollama поддерживает)
                extra_body={"seed": 42},
            )
        except Exception as e:
            last_err = f"LLM error: {e}"
            if attempt < max_retries:
                continue
            return LLMResult(
                question_id=question_id, status="insufficient", answer=None,
                confidence=0.0, explanation=f"LLM недоступна: {e}",
                error=last_err, elapsed_s=round(time.time() - t0, 3),
                model=model, temperature=temperature,
            )

        elapsed = round(time.time() - t0, 3)
        raw = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        tp = getattr(usage, "prompt_tokens", 0) or 0
        tc = getattr(usage, "completion_tokens", 0) or 0

        data = extract_json(raw)
        if data is None:
            last_err = "невалидный JSON"
            if attempt < max_retries:
                continue
            return LLMResult(
                question_id=question_id, status="insufficient", answer=None,
                confidence=0.0, explanation="Модель вернула невалидный JSON",
                raw_response=raw, tokens_prompt=tp, tokens_completion=tc,
                elapsed_s=elapsed, valid_json=False, error=last_err,
                model=model, temperature=temperature,
            )

        data.setdefault("question_id", question_id)
        try:
            parsed = ModelAnswer.model_validate(data)
        except ValidationError as e:
            last_err = f"Pydantic: {e.errors()}"
            if attempt < max_retries:
                continue
            return LLMResult(
                question_id=question_id, status="insufficient", answer=None,
                confidence=0.0, explanation=f"Ответ не прошёл валидацию: {last_err}",
                raw_response=raw, tokens_prompt=tp, tokens_completion=tc,
                elapsed_s=elapsed, valid_json=True, pydantic_ok=False, error=last_err,
                model=model, temperature=temperature,
            )

        if allowed_ids is not None:
            try:
                parsed.check_ids(allowed_ids)
            except ValueError as e:
                last_err = str(e)
                if attempt < max_retries:
                    continue
                return LLMResult(
                    question_id=question_id, status="insufficient", answer=None,
                    confidence=0.0, explanation=f"Невалидные ссылки: {e}",
                    raw_response=raw, tokens_prompt=tp, tokens_completion=tc,
                    elapsed_s=elapsed, valid_json=True, pydantic_ok=True,
                    evidence_in_context=False, error=last_err,
                    model=model, temperature=temperature,
                )
            if parsed.status == "insufficient":
                try:
                    parsed.check_insufficient_no_new_facts(allowed_ids)
                except ValueError as e:
                    last_err = str(e)
                    return LLMResult(
                        question_id=question_id, status="insufficient", answer=None,
                        confidence=0.0, explanation=f"insufficient с выдуманным фактом: {e}",
                        raw_response=raw, tokens_prompt=tp, tokens_completion=tc,
                        elapsed_s=elapsed, valid_json=True, pydantic_ok=True,
                        evidence_in_context=False, error=last_err,
                        model=model, temperature=temperature,
                    )

        return LLMResult(
            question_id=question_id,
            status=parsed.status,
            answer=parsed.answer,
            evidence_ids=parsed.evidence_ids,
            counterevidence_ids=parsed.counterevidence_ids,
            confidence=parsed.confidence,
            explanation=parsed.explanation,
            raw_response=raw,
            tokens_prompt=tp,
            tokens_completion=tc,
            elapsed_s=elapsed,
            valid_json=True,
            pydantic_ok=True,
            evidence_in_context=True,
            model=model,
            temperature=temperature,
        )

    return LLMResult(question_id=question_id, status="insufficient", error=last_err,
                     model=model, temperature=temperature)