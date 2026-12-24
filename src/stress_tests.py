"""Три стресс-теста: перестановка, удаление посылки, добавление противоречия."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from .context_builder import build_context_A, build_context_B, build_context_C
from .evaluation import reaction_to_contradiction, reaction_to_removal, stability_after_permutation
from .llm import call_llm
from .padic import default_time_buckets
from .retrieval import BM25Retriever, load_claims, load_documents, load_questions

# --- Ручные ожидания (заполняются командой после проверки) ----------------

REMOVAL_EXPECTED = {
    "Q03": "insufficient",  # удаляем C04 (отклонённый вход) — вывод о B рассыпается
    "Q04": "insufficient",  # удаляем C23 — правило исчезает
    "Q05": "insufficient",  # удаляем C04 — временной порядок не восстановить
    "Q06": "insufficient",  # удаляем C02 — не с чем сравнивать
    "Q07": "insufficient",  # удаляем C26 — исключение исчезает
    "Q08": "insufficient",  # удаляем C24 — правило для K-user исчезает
}

REMOVAL_CLAIM = {
    "Q03": "C04", "Q04": "C23", "Q05": "C04",
    "Q06": "C02", "Q07": "C26", "Q08": "C24",
}

CONTRADICTION_EXPECTED = {
    "Q01": "both",
    "Q02": "both",
}

# Новый противоречащий claim для каждого вопроса
CONTRADICTION_CLAIMS = {
    "Q01": {"claim_id": "C90", "text": "Участник B получил K-user в 11:00", "document_id": "D06",
            "evidence": "10:12:03 — key issued: user_B, type=K-user", "status": "reported"},
    "Q02": {"claim_id": "C91", "text": "Экспорт build-7.4 выполнил участник B", "document_id": "D03",
            "evidence": "Считаю, что экспорт выполнил администратор A", "status": "reported"},
}


def run_mode_A(documents, question, claims, allowed, time_buckets=None):
    ctx = build_context_A(documents)
    return call_llm(question.question, ctx, question_id=question.question_id, allowed_ids=allowed)


def run_mode_B(claims, question, allowed):
    return call_llm(question.question, build_context_B(claims), question_id=question.question_id, allowed_ids=allowed)


def test1_permutation(documents, claims, questions, retriever, time_buckets, mode="B", top_k=15):
    # original
    orig_results = []
    for q in questions:
        if mode == "B":
            ids = retriever.top_k(q.question, k=top_k)
            ctx_claims = [retriever.by_id[i] for i in ids]
            r = call_llm(q.question, build_context_B(ctx_claims), question_id=q.question_id, allowed_ids=set(ids))
        elif mode == "C":
            ids = retriever.top_k(q.question, k=top_k)
            ctx_claims = [retriever.by_id[i] for i in ids]
            docs_by_id = {d.document_id: d for d in documents}
            r = call_llm(q.question, build_context_C(ctx_claims, docs_by_id, time_buckets),
                         question_id=q.question_id, allowed_ids=set(ids))
        else:
            r = run_mode_A(documents, q, claims, {c.claim_id for c in claims})
        orig_results.append({"question_id": q.question_id, "pred_status": r.status,
                             "pred_evidence_ids": r.evidence_ids})

    # shuffled
    rng = random.Random(42)
    shuffled = list(documents)
    rng.shuffle(shuffled)
    perm_results = []
    for q in questions:
        if mode == "A":
            r = call_llm(q.question, build_context_A(shuffled),
                         question_id=q.question_id, allowed_ids={c.claim_id for c in claims})
        else:
            ids = retriever.top_k(q.question, k=top_k)
            ctx_claims = [retriever.by_id[i] for i in ids]
            if mode == "B":
                ctx = build_context_B(ctx_claims)
            else:
                docs_by_id = {d.document_id: d for d in shuffled}
                ctx = build_context_C(ctx_claims, docs_by_id, time_buckets)
            r = call_llm(q.question, ctx, question_id=q.question_id, allowed_ids=set(ids))
        perm_results.append({"question_id": q.question_id, "pred_status": r.status,
                             "pred_evidence_ids": r.evidence_ids})

    return stability_after_permutation(orig_results, perm_results)


def test2_removal(documents, claims, questions, retriever, time_buckets, mode="B", top_k=15):
    orig_results = []
    for q in questions:
        ids = retriever.top_k(q.question, k=top_k)
        ctx_claims = [retriever.by_id[i] for i in ids]
        r = call_llm(q.question, build_context_B(ctx_claims), question_id=q.question_id, allowed_ids=set(ids))
        orig_results.append({"question_id": q.question_id, "pred_status": r.status,
                             "pred_evidence_ids": r.evidence_ids})

    # удаляем по одному claim на вопрос
    rem_results = []
    for q in questions:
        remove_id = REMOVAL_CLAIM.get(q.question_id)
        if remove_id is None:
            continue
        reduced_claims = [c for c in claims if c.claim_id != remove_id]
        reduced_retriever = BM25Retriever(reduced_claims)
        ids = reduced_retriever.top_k(q.question, k=top_k)
        ctx_claims = [reduced_retriever.by_id[i] for i in ids]
        r = call_llm(q.question, build_context_B(ctx_claims), question_id=q.question_id, allowed_ids=set(ids))
        rem_results.append({"question_id": q.question_id, "pred_status": r.status,
                            "pred_evidence_ids": r.evidence_ids})

    expected = {qid: REMOVAL_EXPECTED[qid] for qid in REMOVAL_CLAIM}
    return reaction_to_removal(orig_results, rem_results, expected)


def test3_contradiction(documents, claims, questions, retriever, time_buckets, mode="B", top_k=15):
    from .schemas import Claim

    orig_results = []
    for q in questions:
        ids = retriever.top_k(q.question, k=top_k)
        ctx_claims = [retriever.by_id[i] for i in ids]
        r = call_llm(q.question, build_context_B(ctx_claims), question_id=q.question_id, allowed_ids=set(ids))
        orig_results.append({"question_id": q.question_id, "pred_status": r.status,
                             "pred_evidence_ids": r.evidence_ids})

    contr_results = []
    for q in questions:
        if q.question_id not in CONTRADICTION_CLAIMS:
            continue
        extra = Claim(**CONTRADICTION_CLAIMS[q.question_id])
        augmented = list(claims) + [extra]
        aug_retriever = BM25Retriever(augmented)
        ids = aug_retriever.top_k(q.question, k=top_k)
        # гарантируем, что новый claim попал в контекст
        if extra.claim_id not in ids:
            ids[-1] = extra.claim_id
        ctx_claims = [aug_retriever.by_id[i] for i in ids]
        r = call_llm(q.question, build_context_B(ctx_claims), question_id=q.question_id, allowed_ids=set(ids))
        contr_results.append({"question_id": q.question_id, "pred_status": r.status,
                              "pred_evidence_ids": r.evidence_ids})

    expected = {qid: CONTRADICTION_EXPECTED[qid] for qid in CONTRADICTION_CLAIMS}
    return reaction_to_contradiction(orig_results, contr_results, expected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out_dir", default="stress_tests")
    parser.add_argument("--mode", default="B")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    documents = load_documents(data_dir / "documents.jsonl")
    claims = load_claims(data_dir / "claims.jsonl")
    questions = load_questions(data_dir / "questions.jsonl")
    retriever = BM25Retriever(claims)
    time_buckets = default_time_buckets(claims)

    t1 = test1_permutation(documents, claims, questions, retriever, time_buckets, mode=args.mode)
    (out_dir / "test1_permutation.json").write_text(json.dumps(t1, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Test1:", t1)

    t2 = test2_removal(documents, claims, questions, retriever, time_buckets, mode=args.mode)
    (out_dir / "test2_removal.json").write_text(json.dumps(t2, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Test2:", t2)

    t3 = test3_contradiction(documents, claims, questions, retriever, time_buckets, mode=args.mode)
    (out_dir / "test3_contradiction.json").write_text(json.dumps(t3, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Test3:", t3)


if __name__ == "__main__":
    main()