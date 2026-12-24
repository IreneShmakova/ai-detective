import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval import load_claims, load_documents, load_questions


@pytest.fixture(scope="session")
def documents():
    return load_documents(ROOT / "data" / "documents.jsonl")


@pytest.fixture(scope="session")
def claims():
    return load_claims(ROOT / "data" / "claims.jsonl")


@pytest.fixture(scope="session")
def questions():
    return load_questions(ROOT / "data" / "questions.jsonl")