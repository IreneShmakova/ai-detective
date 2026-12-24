"""Метрики качества и устойчивости."""
from __future__ import annotations

from dataclasses import dataclass

from .schemas import ModelAnswer, Question


@dataclass
class Metrics:
    accuracy: float = 0.0
    evidence_precision: float = 0.0
    evidence_recall: float = 0.0
    evidence_f1: float = 0.0
    counterevidence_recall: float = 0.0
    both_recall: float = 0.0
    insufficient_recall: float = 0.0
    overconfident_insufficient: float = 0.0
    avg_confidence: float = 0.0
    avg_tokens: float = 0.0
    avg_time_s: float = 0.0
    n: int = 0


def _set_metrics(gold: list[str], pred: list[str]) -> tuple[float, float, float]:
    g, p = set(gold), set(pred)
    if not g and not p:
        return 1.0, 1.0, 1.0
    tp = len(g & p)
    prec = tp / len(p) if p else 0.0
    rec = tp / len(g) if g else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


def compute_metrics(rows: list[dict]) -> Metrics:
    """rows: список словарей с ключами gold_*, pred_*, confidence, tokens, elapsed_s."""
    m = Metrics()
    n = len(rows)
    if n == 0:
        return m
    m.n = n
    acc = 0
    ep = er = ef = 0.0
    cr = 0.0
    br = 0.0
    ir = 0.0
    oi = 0
    conf = 0.0
    toks = 0
    tm = 0.0

    for r in rows:
        acc += int(r["gold_status"] == r["pred_status"])
        p, rec, f1 = _set_metrics(r["gold_evidence_ids"], r["pred_evidence_ids"])
        ep += p; er += rec; ef += f1
        if r["gold_counterevidence_ids"]:
            cr += len(set(r["gold_counterevidence_ids"]) & set(r["pred_counterevidence_ids"])) / len(set(r["gold_counterevidence_ids"]))
        else:
            cr += 1.0
        br += int(r["gold_status"] == "both" and r["pred_status"] == "both")
        ir += int(r["gold_status"] == "insufficient" and r["pred_status"] == "insufficient")
        if r["gold_status"] == "insufficient" and r["pred_status"] != "insufficient" and r.get("confidence", 0) >= 0.7:
            oi += 1
        conf += r.get("confidence", 0.0)
        toks += r.get("tokens", 0)
        tm += r.get("elapsed_s", 0.0)

    m.accuracy = acc / n
    m.evidence_precision = ep / n
    m.evidence_recall = er / n
    m.evidence_f1 = ef / n
    m.counterevidence_recall = cr / n
    n_both = sum(1 for r in rows if r["gold_status"] == "both")
    m.both_recall = br / n_both if n_both else 1.0
    n_ins = sum(1 for r in rows if r["gold_status"] == "insufficient")
    m.insufficient_recall = ir / n_ins if n_ins else 1.0
    m.overconfident_insufficient = oi / n
    m.avg_confidence = conf / n
    m.avg_tokens = toks / n
    m.avg_time_s = tm / n
    return m


def stability_after_permutation(orig_rows: list[dict], perm_rows: list[dict]) -> dict:
    """Доля изменившихся статусов и стабильность evidence_ids (Jaccard)."""
    by_q_o = {r["question_id"]: r for r in orig_rows}
    by_q_p = {r["question_id"]: r for r in perm_rows}
    changed = 0
    jaccards = []
    for qid, r in by_q_o.items():
        if qid not in by_q_p:
            continue
        rp = by_q_p[qid]
        if r["pred_status"] != rp["pred_status"]:
            changed += 1
        a, b = set(r["pred_evidence_ids"]), set(rp["pred_evidence_ids"])
        if not a and not b:
            jaccards.append(1.0)
        elif not a or not b:
            jaccards.append(0.0)
        else:
            jaccards.append(len(a & b) / len(a | b))
    n = len(by_q_o)
    return {
        "status_changed_rate": changed / n if n else 0.0,
        "evidence_jaccard_mean": sum(jaccards) / len(jaccards) if jaccards else 0.0,
    }


def reaction_to_removal(orig_rows: list[dict], rem_rows: list[dict], expected: dict[str, str]) -> dict:
    """Доля вопросов, где статус изменился на ожидаемый."""
    by_q_o = {r["question_id"]: r for r in orig_rows}
    by_q_r = {r["question_id"]: r for r in rem_rows}
    ok = 0
    total = 0
    details = {}
    for qid, exp in expected.items():
        if qid not in by_q_r or qid not in by_q_o:
            continue
        total += 1
        actual = by_q_r[qid]["pred_status"]
        good = actual == exp
        ok += int(good)
        details[qid] = {"expected": exp, "actual": actual, "ok": good}
    return {"match_rate": ok / total if total else 0.0, "details": details}


def reaction_to_contradiction(orig_rows: list[dict], contr_rows: list[dict], expected: dict[str, str]) -> dict:
    return reaction_to_removal(orig_rows, contr_rows, expected)