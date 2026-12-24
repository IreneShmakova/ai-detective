from __future__ import annotations

from .padic import ClaimEncoding, encode_claim, group_by_branches
from .schemas import Claim, Document


def build_context_A(documents: list[Document]) -> str:
    """Режим A: полный текст всех документов в фиксированном порядке."""
    parts: list[str] = []
    for d in documents:
        parts.append(f"=== {d.document_id} | {d.title} | {d.source_type} | {d.created_at} ===")
        parts.append(d.text)
        parts.append("")
    return "\n".join(parts)


def build_context_B(claims: list[Claim]) -> str:
    """Режим B: плоский список claims (top-15 от BM25)."""
    return "\n".join(f"{c.claim_id}: {c.text} [status={c.status}, doc={c.document_id}]" for c in claims)


def build_context_C(
    claims: list[Claim],
    documents_by_id: dict[str, Document],
    time_buckets: dict[str, str] | None = None,
) -> str:
    """Режим C: те же claims, сгруппированные по p-adic ветвям; внутри — по времени."""
    encodings: list[ClaimEncoding] = []
    for c in claims:
        doc = documents_by_id.get(c.document_id)
        src_type = doc.source_type if doc else "irrelevant"
        tb = (time_buckets or {}).get(c.claim_id, "unknown")
        encodings.append(encode_claim(c, src_type, tb))

    branches = group_by_branches(encodings)
    by_id = {c.claim_id: c for c in claims}

    parts: list[str] = []
    for path in sorted(branches.keys()):
        label = branches[path][0].label
        parts.append(f"ВЕТВЬ {list(path)} — {label}")
        for e in branches[path]:
            c = by_id[e.claim_id]
            parts.append(f"{c.claim_id}: {c.text} [status={c.status}, doc={c.document_id}]")
        parts.append("")
    return "\n".join(parts).rstrip()


def branch_summary(
    claims: list[Claim],
    documents_by_id: dict[str, Document],
    time_buckets: dict[str, str] | None = None,
) -> dict[tuple[int, int, int], list[str]]:
    """Для отображения ветвей в Streamlit: путь -> список claim_id."""
    encodings = []
    for c in claims:
        doc = documents_by_id.get(c.document_id)
        src_type = doc.source_type if doc else "irrelevant"
        tb = (time_buckets or {}).get(c.claim_id, "unknown")
        encodings.append(encode_claim(c, src_type, tb))
    branches = group_by_branches(encodings)
    return {path: [e.claim_id for e in items] for path, items in branches.items()}