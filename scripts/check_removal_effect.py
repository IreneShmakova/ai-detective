from pathlib import Path
from src.retrieval import BM25Retriever, load_claims, load_questions
from src.stress_tests import REMOVAL_CLAIM

claims = load_claims("data/claims.jsonl")
questions = load_questions("data/questions.jsonl")
retriever = BM25Retriever(claims)

for q in questions:
    rid = REMOVAL_CLAIM.get(q.question_id)
    if not rid:
        continue
    orig_ids = retriever.top_k(q.question, k=15)
    reduced = [c for c in claims if c.claim_id != rid]
    r2 = BM25Retriever(reduced)
    new_ids = r2.top_k(q.question, k=15)
    print(q.question_id, "remove", rid,
          "in_orig_top15:", rid in orig_ids,
          "in_new_top15:", rid in new_ids,
          "added:", set(new_ids) - set(orig_ids))