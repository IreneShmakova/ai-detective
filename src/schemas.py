from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

Status = Literal["entailed", "contradicted", "both", "insufficient"]
ClaimStatus = Literal["direct", "reported", "inferred", "disputed"]


class Document(BaseModel):
    document_id: str
    title: str
    source_type: str
    created_at: str
    author: str
    text: str


class Claim(BaseModel):
    claim_id: str
    text: str
    document_id: str
    evidence: str
    status: ClaimStatus


class Question(BaseModel):
    question_id: str
    question: str
    gold_status: Status
    gold_answer: str
    gold_evidence_ids: list[str] = Field(default_factory=list)
    gold_counterevidence_ids: list[str] = Field(default_factory=list)


class ModelAnswer(BaseModel):
    question_id: str = ""
    status: Status
    answer: Optional[str] = None
    evidence_ids: list[str] = Field(default_factory=list)
    counterevidence_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str = ""

    @field_validator("confidence")
    @classmethod
    def _round(cls, v: float) -> float:
        return round(float(v), 3)

    @model_validator(mode="after")
    def _check_both(self) -> "ModelAnswer":
        if self.status == "both":
            if not self.evidence_ids:
                raise ValueError("status=both требует непустой evidence_ids")
            if not self.counterevidence_ids:
                raise ValueError("status=both требует непустой counterevidence_ids")
        if self.status == "insufficient":
            if not self.explanation.strip():
                raise ValueError("status=insufficient требует explanation с указанием нехватки")
        return self

    def check_ids(self, allowed_ids: set[str]) -> None:
        """Проверяет, что все идентификаторы существуют в допустимом множестве."""
        unknown = [i for i in (self.evidence_ids + self.counterevidence_ids) if i not in allowed_ids]
        if unknown:
            raise ValueError(f"несуществующие evidence_id: {unknown}")

    def check_insufficient_no_new_facts(self, allowed_ids: set[str]) -> None:
        """Грубая проверка: в explanation при insufficient не должно быть id вне контекста."""
        import re

        found = set(re.findall(r"\bC\d{2,3}\b", self.explanation))
        unknown = [i for i in found if i not in allowed_ids]
        if unknown:
            raise ValueError(f"insufficient: explanation ссылается на неизвестные id: {unknown}")