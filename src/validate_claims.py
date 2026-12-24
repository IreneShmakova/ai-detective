"""Автопроверка досье: уникальность id, дословность evidence, статусы."""
from __future__ import annotations

import sys
from pathlib import Path

from .retrieval import load_claims, load_documents, load_questions


def validate(data_dir: str | Path = "data") -> list[str]:
    data_dir = Path(data_dir)
    docs = {d.document_id: d for d in load_documents(data_dir / "documents.jsonl")}
    claims = load_claims(data_dir / "claims.jsonl")
    questions = load_questions(data_dir / "questions.jsonl")

    errors: list[str] = []
    seen: set[str] = set()
    for c in claims:
        if c.claim_id in seen:
            errors.append(f"duplicate claim_id: {c.claim_id}")
        seen.add(c.claim_id)
        if c.document_id not in docs:
            errors.append(f"{c.claim_id}: unknown document_id {c.document_id}")
            continue
        if c.evidence not in docs[c.document_id].text:
            errors.append(f"{c.claim_id}: evidence не дословно в {c.document_id}")
        if c.status not in {"direct", "reported", "inferred", "disputed"}:
            errors.append(f"{c.claim_id}: недопустимый status {c.status}")

    q_seen: set[str] = set()
    for q in questions:
        if q.question_id in q_seen:
            errors.append(f"duplicate question_id: {q.question_id}")
        q_seen.add(q.question_id)
        for i in q.gold_evidence_ids + q.gold_counterevidence_ids:
            if i not in seen:
                errors.append(f"{q.question_id}: неизвестный gold id {i}")
        if q.gold_status == "both":
            if not q.gold_evidence_ids or not q.gold_counterevidence_ids:
                errors.append(f"{q.question_id}: both требует оба списка")
        if q.gold_status == "insufficient":
            if q.gold_evidence_ids or q.gold_counterevidence_ids:
                errors.append(f"{q.question_id}: insufficient требует пустых списков")

    return errors


def main() -> int:
    errors = validate("data")
    if errors:
        print("\n".join(errors))
        return 1
    print("OK: досье валидно")
    return 0


if __name__ == "__main__":
    sys.exit(main())