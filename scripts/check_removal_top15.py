# scripts/check_removal_top15.py
from __future__ import annotations

import json
from pathlib import Path

from src.retrieval import build_retriever, load_questions

ROOT = Path(__file__).resolve().parent.parent
CLAIMS = ROOT / "data" / "claims.jsonl"
QUESTIONS = ROOT / "data" / "questions.jsonl"
OUT = ROOT / "scripts" / "top15_dump.json"


def main() -> None:
    retriever = build_retriever(CLAIMS)
    questions = load_questions(QUESTIONS)

    dump: dict[str, list[str]] = {}
    for q in questions:
        top = retriever.top_k(q.question, k=15)
        dump[q.question_id] = top
        print(f"{q.question_id}: {top}")

    OUT.write_text(json.dumps(dump, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()