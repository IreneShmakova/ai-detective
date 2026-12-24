import pytest
from pydantic import ValidationError

from src.schemas import ModelAnswer


def test_valid_answer():
    a = ModelAnswer.model_validate({
        "question_id": "Q01", "status": "entailed", "answer": "10:12",
        "evidence_ids": ["C01"], "counterevidence_ids": [], "confidence": 0.9,
        "explanation": "C01 подтверждает",
    })
    assert a.status == "entailed"


def test_invalid_status():
    with pytest.raises(ValidationError):
        ModelAnswer.model_validate({
            "question_id": "Q01", "status": "maybe", "answer": None,
            "evidence_ids": [], "counterevidence_ids": [], "confidence": 0.5,
            "explanation": "",
        })


def test_confidence_out_of_range():
    with pytest.raises(ValidationError):
        ModelAnswer.model_validate({
            "question_id": "Q01", "status": "entailed", "answer": "x",
            "evidence_ids": ["C01"], "counterevidence_ids": [], "confidence": 1.5,
            "explanation": "x",
        })


def test_both_without_counterevidence_rejected():
    with pytest.raises(ValidationError):
        ModelAnswer.model_validate({
            "question_id": "Q09", "status": "both", "answer": "x",
            "evidence_ids": ["C06"], "counterevidence_ids": [], "confidence": 0.5,
            "explanation": "x",
        })


def test_unknown_evidence_id_rejected():
    a = ModelAnswer.model_validate({
        "question_id": "Q01", "status": "entailed", "answer": "x",
        "evidence_ids": ["C999"], "counterevidence_ids": [], "confidence": 0.5,
        "explanation": "x",
    })
    with pytest.raises(ValueError):
        a.check_ids({"C01", "C02"})