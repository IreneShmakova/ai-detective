from src.retrieval import BM25Retriever


def test_bm25_returns_no_more_than_15(claims):
    r = BM25Retriever(claims)
    ids = r.top_k("экспорт build-7.4 user_A", k=15)
    assert len(ids) <= 15
    assert len(set(ids)) == len(ids)


def test_b_and_c_get_same_claim_ids(claims, questions):
    r = BM25Retriever(claims)
    for q in questions:
        ids_b = r.top_k(q.question, k=15)
        ids_c = r.top_k(q.question, k=15)  # тот же retrieval
        assert ids_b == ids_c