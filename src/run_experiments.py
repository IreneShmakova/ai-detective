"""Прогон режимов A, B, C по 12 вопросам, сохранение результатов."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .context_builder import build_context_A, build_context_B, build_context_C
from .evaluation import compute_metrics
from .llm import call_llm
from .padic import default_time_buckets
from .retrieval import BM25Retriever, load_claims, load_documents, load_questions


def _answers_to_rows(results: list[dict], questions: dict) -> list[dict]:
    rows = []
    for r in results:
        q = questions[r["question_id"]]
        rows.append({
            "question_id": r["question_id"],
            "gold_status": q.gold_status,
            "pred_status": r["status"],
            "gold_evidence_ids": q.gold_evidence_ids,
            "pred_evidence_ids": r["evidence_ids"],
            "gold_counterevidence_ids": q.gold_counterevidence_ids,
            "pred_counterevidence_ids": r["counterevidence_ids"],
            "confidence": r["confidence"],
            "tokens": r["tokens_prompt"] + r["tokens_completion"],
            "elapsed_s": r["elapsed_s"],
        })
    return rows


def run_mode(mode: str, claims, documents, questions, retriever, time_buckets, top_k=15) -> list[dict]:
    docs_by_id = {d.document_id: d for d in documents}
    results = []
    for q in questions:
        if mode == "A":
            context = build_context_A(documents)
            allowed = {c.claim_id for c in claims}
        elif mode == "B":
            ids = retriever.top_k(q.question, k=top_k)
            ctx_claims = [retriever.by_id[i] for i in ids]
            context = build_context_B(ctx_claims)
            allowed = set(ids)
        elif mode == "C":
            ids = retriever.top_k(q.question, k=top_k)
            ctx_claims = [retriever.by_id[i] for i in ids]
            context = build_context_C(ctx_claims, docs_by_id, time_buckets)
            allowed = set(ids)
        else:
            raise ValueError(mode)

        r = call_llm(q.question, context, question_id=q.question_id, allowed_ids=allowed)
        results.append({
            "question_id": q.question_id,
            "mode": mode,
            "status": r.status,
            "answer": r.answer,
            "evidence_ids": r.evidence_ids,
            "counterevidence_ids": r.counterevidence_ids,
            "confidence": r.confidence,
            "explanation": r.explanation,
            "tokens_prompt": r.tokens_prompt,
            "tokens_completion": r.tokens_completion,
            "elapsed_s": r.elapsed_s,
            "valid_json": r.valid_json,
            "pydantic_ok": r.pydantic_ok,
            "evidence_in_context": r.evidence_in_context,
            "error": r.error,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--top_k", type=int, default=15)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    documents = load_documents(data_dir / "documents.jsonl")
    claims = load_claims(data_dir / "claims.jsonl")
    questions = load_questions(data_dir / "questions.jsonl")
    retriever = BM25Retriever(claims)
    time_buckets = default_time_buckets(claims)

    q_by_id = {q.question_id: q for q in questions}
    summary = {}

    for mode in ["A", "B", "C"]:
        results = run_mode(mode, claims, documents, questions, retriever, time_buckets, top_k=args.top_k)
        out_path = out_dir / f"mode_{mode.lower()}.json"
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        rows = _answers_to_rows(results, q_by_id)
        m = compute_metrics(rows)
        summary[mode] = m.__dict__
        print(f"[{mode}] accuracy={m.accuracy:.3f} evF1={m.evidence_f1:.3f} "
              f"both={m.both_recall:.3f} ins={m.insufficient_recall:.3f} "
              f"avg_tokens={m.avg_tokens:.0f} avg_time={m.avg_time_s:.2f}s")

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Готово. Результаты в {out_dir}")


if __name__ == "__main__":
    main()