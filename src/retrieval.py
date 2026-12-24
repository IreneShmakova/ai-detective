from __future__ import annotations

import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from .schemas import Claim, Document, Question


def tokenize(text: str) -> list[str]:
    """Простая токенизация: слова + числа, нижний регистр."""
    return re.findall(r"\w+", text.lower())


def load_documents(path: str | Path) -> list[Document]:
    path = Path(path)
    return [Document.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_claims(path: str | Path) -> list[Claim]:
    path = Path(path)
    return [Claim.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_questions(path: str | Path) -> list[Question]:
    path = Path(path)
    return [Question.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


class BM25Retriever:
    """BM25 по корпусу утверждений. Возвращает не более k claim_id."""

    def __init__(self, claims: list[Claim]) -> None:
        self.claims = claims
        self.by_id = {c.claim_id: c for c in claims}
        self.corpus = [tokenize(f"{c.text} {c.evidence}") for c in claims]
        self.bm25 = BM25Okapi(self.corpus)

    def top_k(self, query: str, k: int = 15) -> list[str]:
        k = min(k, len(self.claims))
        q = tokenize(query)
        scores = self.bm25.get_scores(q)
        order = sorted(range(len(self.claims)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.claims[i].claim_id for i in order]

    def scores(self, query: str) -> dict[str, float]:
        q = tokenize(query)
        s = self.bm25.get_scores(q)
        return {self.claims[i].claim_id: float(s[i]) for i in range(len(self.claims))}


def build_retriever(claims_path: str | Path) -> BM25Retriever:
    return BM25Retriever(load_claims(claims_path))