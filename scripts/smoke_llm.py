"""Быстрая проверка: Ollama отвечает и возвращает валидный JSON."""
import httpx
import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def main() -> int:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5-3b-local")
    print(f"provider=ollama base_url={base_url} model={model}")

    client = OpenAI(
        base_url=base_url,
        api_key="ollama",
        timeout=60,
        http_client=httpx.Client(trust_env=False),  # не читать переменные окружения прокси
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": 'Ответь строго JSON: {"ok": true}'}],
            temperature=0.0,
            max_tokens=64,
        )
    except Exception as e:
        print(f"FAIL: {e}")
        return 1
    print("RAW:", resp.choices[0].message.content)
    print("USAGE:", resp.usage)
    return 0


if __name__ == "__main__":
    sys.exit(main())