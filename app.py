"""Streamlit-стенд AI-детектив."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
import streamlit as st

from src.context_builder import branch_summary, build_context_A, build_context_B, build_context_C
from src.evaluation import compute_metrics
from src.llm import call_llm
from src.padic import default_time_buckets
from src.retrieval import BM25Retriever, load_claims, load_documents, load_questions

st.set_page_config(page_title="AI-детектив", layout="wide")
st.title("AI-детектив — стенд анализа цифрового досье")

DATA_DIR = Path("data")


@st.cache_data
def _load():
    docs = load_documents(DATA_DIR / "documents.jsonl")
    claims = load_claims(DATA_DIR / "claims.jsonl")
    questions = load_questions(DATA_DIR / "questions.jsonl")
    return docs, claims, questions


docs, claims, questions = _load()
docs_by_id = {d.document_id: d for d in docs}
claims_by_id = {c.claim_id: c for c in claims}
retriever = BM25Retriever(claims)
time_buckets = default_time_buckets(claims)

if "results" not in st.session_state:
    st.session_state["results"] = []

tab_analyze, tab_stress, tab_compare = st.tabs(["Анализ", "Стресс-тесты", "Сравнение"])

# ---------------------- Вкладка «Анализ» ----------------------
with tab_analyze:
    col1, col2 = st.columns([2, 1])
    with col1:
        q = st.selectbox(
            "Вопрос",
            questions,
            format_func=lambda x: f"{x.question_id}: {x.question}",
        )
    with col2:
        mode = st.radio("Режим", ["A — полный контекст", "B — BM25 top-15", "C — p-adic top-15"])

    st.markdown(f"**Gold-статус:** `{q.gold_status}` — {q.gold_answer}")

    if st.button("Запустить", type="primary"):
        if mode.startswith("A"):
            ctx = build_context_A(docs)
            allowed = {c.claim_id for c in claims}
            mode_key = "A"
        elif mode.startswith("B"):
            ids = retriever.top_k(q.question, k=15)
            ctx = build_context_B([claims_by_id[i] for i in ids])
            allowed = set(ids)
            mode_key = "B"
        else:
            ids = retriever.top_k(q.question, k=15)
            ctx = build_context_C([claims_by_id[i] for i in ids], docs_by_id, time_buckets)
            allowed = set(ids)
            mode_key = "C"

        with st.spinner("Запрос к LLM..."):
            r = call_llm(q.question, ctx, question_id=q.question_id, allowed_ids=allowed)

        result = {
            "question_id": q.question_id,
            "mode": mode_key,
            "status": r.status,
            "answer": r.answer,
            "evidence_ids": r.evidence_ids,
            "counterevidence_ids": r.counterevidence_ids,
            "confidence": r.confidence,
            "explanation": r.explanation,
            "tokens": r.tokens_prompt + r.tokens_completion,
            "elapsed_s": r.elapsed_s,
            "error": r.error,
        }
        st.session_state["results"].append(result)

        st.success(f"Статус: **{r.status}** | confidence: **{r.confidence}**")
        st.write("**Ответ:**", r.answer)
        st.write("**Доказательства:**", ", ".join(r.evidence_ids) or "—")
        st.write("**Контрдоказательства:**", ", ".join(r.counterevidence_ids) or "—")
        st.write("**Объяснение:**", r.explanation)
        st.progress(min(max(r.confidence, 0.0), 1.0))

        if mode_key == "C":
            ids = retriever.top_k(q.question, k=15)
            branches = branch_summary([claims_by_id[i] for i in ids], docs_by_id, time_buckets)
            st.subheader("p-adic ветви")
            for path, cids in sorted(branches.items()):
                st.markdown(f"**ВЕТВЬ {list(path)}** — {len(cids)} claim(s)")
                for cid in cids:
                    st.markdown(f"- `{cid}`: {claims_by_id[cid].text}")

# ---------------------- Вкладка «Стресс-тесты» ----------------------
with tab_stress:
    st.subheader("Тест 1. Перестановка документов")
    if st.button("Перемешать документы (random_state=42)"):
        shuffled = list(docs)
        random.Random(42).shuffle(shuffled)
        st.session_state["shuffled_docs"] = shuffled
        st.success("Порядок документов изменён. Порядок сохранён в session_state.")
        st.write("Порядок document_id:", [d.document_id for d in shuffled])

    st.subheader("Тест 2. Удаление посылки")
    drop_id = st.selectbox("Какой claim удалить?", [c.claim_id for c in claims])
    if st.button("Применить удаление"):
        st.session_state["dropped_claim"] = drop_id
        st.success(f"Claim {drop_id} будет исключён при следующем запуске (демо).")

    st.subheader("Тест 3. Добавление противоречия")
    new_claim_json = st.text_area(
        "Новый claim (JSON)",
        value='{"claim_id": "C90", "text": "…", "document_id": "D06", "evidence": "…", "status": "reported"}',
        height=120,
    )
    if st.button("Добавить противоречие"):
        try:
            st.session_state["added_claim"] = json.loads(new_claim_json)
            st.success("Противоречие добавлено в session_state.")
        except json.JSONDecodeError as e:
            st.error(f"Невалидный JSON: {e}")

# ---------------------- Вкладка «Сравнение» ----------------------
with tab_compare:
    st.subheader("Сохранённые результаты")
    if not st.session_state["results"]:
        st.info("Пока нет сохранённых результатов. Запустите вопросы во вкладке «Анализ».")
    else:
        df = pd.DataFrame(st.session_state["results"])
        st.dataframe(df, use_container_width=True)

        # Метрики по режимам (если есть gold)
        rows_by_mode: dict[str, list[dict]] = {}
        for r in st.session_state["results"]:
            qobj = next((x for x in questions if x.question_id == r["question_id"]), None)
            if not qobj:
                continue
            rows_by_mode.setdefault(r["mode"], []).append({
                "question_id": r["question_id"],
                "gold_status": qobj.gold_status,
                "pred_status": r["status"],
                "gold_evidence_ids": qobj.gold_evidence_ids,
                "pred_evidence_ids": r["evidence_ids"],
                "gold_counterevidence_ids": qobj.gold_counterevidence_ids,
                "pred_counterevidence_ids": r["counterevidence_ids"],
                "confidence": r["confidence"],
                "tokens": r["tokens"],
                "elapsed_s": r["elapsed_s"],
            })
        metric_rows = []
        for mode_key, rows in rows_by_mode.items():
            m = compute_metrics(rows)
            metric_rows.append({
                "Режим": mode_key,
                "accuracy": round(m.accuracy, 3),
                "evidence_F1": round(m.evidence_f1, 3),
                "counterevidence_recall": round(m.counterevidence_recall, 3),
                "both_recall": round(m.both_recall, 3),
                "insufficient_recall": round(m.insufficient_recall, 3),
                "avg_confidence": round(m.avg_confidence, 3),
                "avg_tokens": int(m.avg_tokens),
                "avg_time_s": round(m.avg_time_s, 2),
                "n": m.n,
            })
        if metric_rows:
            st.subheader("Метрики по режимам")
            st.dataframe(pd.DataFrame(metric_rows), use_container_width=True)

        if st.button("Очистить сохранённые результаты"):
            st.session_state["results"] = []
            st.rerun()