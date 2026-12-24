"""p-adic организация доказательств (p=3, путь [a0, a1, a2]).

Уровни:
  a0 — тип источника:  0 системный/документальный, 1 свидетельство, 2 правило/интерпретация
  a1 — логический статус: 0 установленный факт, 1 сообщение/предположение, 2 спорное/исключение
  a2 — время: 0 до события, 1 во время события, 2 после/неизвестно

Код: x = a0 + a1*3 + a2*3^2.
Расстояние: d_3(x, y) = 3^(-k), где k — число совпадающих начальных уровней;
при полном совпадении пути расстояние считается нулевым.
"""
from __future__ import annotations

from dataclasses import dataclass



SOURCE_TYPE_TO_A0: dict[str, int] = {
    "system_log": 0,
    "incident_report": 0,
    "timeline": 0,
    # свидетельства
    "statement": 1,
    "chat_log": 1,
    # правила/интерпретации
    "regulation": 2,
    "interpretation": 2,
    # нерелевантные — отправляем в интерпретации (не должны попадать в top-15)
    "irrelevant": 2,
}

# a1: логический статус claim
CLAIM_STATUS_TO_A1: dict[str, int] = {
    "direct": 0,      # установленный факт
    "inferred": 0,    # вывод из установленных фактов — тоже «установленный»
    "reported": 1,    # сообщение/предположение
    "disputed": 2,    # спорное/исключение
}

# a2: время
TIME_TO_A2: dict[str, int] = {
    "before": 0,      # до события
    "during": 1,      # во время события
    "after": 2,       # после события
    "unknown": 2,     # неизвестно
}

BRANCH_LABELS: dict[tuple[int, int, int], str] = {
    (0, 0, 0): "системные подтверждённые факты до события",
    (0, 0, 1): "системные подтверждённые факты во время события",
    (0, 0, 2): "системные подтверждённые факты после события",
    (0, 1, 0): "системные сообщения до события",
    (0, 1, 1): "системные сообщения во время события",
    (0, 1, 2): "системные сообщения после события",
    (0, 2, 0): "системные спорные/исключения до события",
    (0, 2, 1): "системные спорные/исключения во время события",
    (0, 2, 2): "системные спорные/исключения после события",
    (1, 0, 0): "подтверждённые свидетельства до события",
    (1, 0, 1): "подтверждённые свидетельства во время события",
    (1, 0, 2): "подтверждённые свидетельства после события",
    (1, 1, 0): "сообщения свидетелей до события",
    (1, 1, 1): "сообщения свидетелей во время события",
    (1, 1, 2): "сообщения свидетелей после события",
    (1, 2, 0): "спорные свидетельства до события",
    (1, 2, 1): "спорные свидетельства во время события",
    (1, 2, 2): "спорные свидетельства после события",
    (2, 0, 0): "правила/интерпретации до события",
    (2, 0, 1): "правила/интерпретации во время события",
    (2, 0, 2): "правила/интерпретации после события",
    (2, 1, 0): "правила/интерпретации (сообщения) до события",
    (2, 1, 1): "правила/интерпретации (сообщения) во время события",
    (2, 1, 2): "правила/интерпретации (сообщения) после события",
    (2, 2, 0): "правила/интерпретации (спорные) до события",
    (2, 2, 1): "правила/интерпретации (спорные) во время события",
    (2, 2, 2): "правила/интерпретации (спорные) после события",
}


def code_of(a0: int, a1: int, a2: int) -> int:
    """x = a0 + a1*3 + a2*3^2."""
    if not (0 <= a0 <= 2 and 0 <= a1 <= 2 and 0 <= a2 <= 2):
        raise ValueError("уровни должны быть в {0,1,2}")
    return a0 + a1 * 3 + a2 * 9


def path_of(code: int) -> tuple[int, int, int]:
    """Извлекает [a0, a1, a2] из кода."""
    if not (0 <= code < 27):
        raise ValueError("код должен быть в [0, 26]")
    a0 = code % 3
    a1 = (code // 3) % 3
    a2 = (code // 9) % 3
    return (a0, a1, a2)


def path_to_code(path: tuple[int, int, int]) -> int:
    return code_of(*path)


def padic_distance_from_codes(x: int, y: int) -> float:
    """p-adic расстояние по кодам. НЕ abs(x - y)!"""
    px, py = path_of(x), path_of(y)
    k = 0
    for a, b in zip(px, py):
        if a == b:
            k += 1
        else:
            break
    if k == 3:
        return 0.0
    return 3.0 ** (-k)


def padic_distance_from_paths(px: tuple[int, int, int], py: tuple[int, int, int]) -> float:
    return padic_distance_from_codes(path_to_code(px), path_to_code(py))


@dataclass(frozen=True)
class ClaimEncoding:
    claim_id: str
    a0: int
    a1: int
    a2: int

    @property
    def code(self) -> int:
        return code_of(self.a0, self.a1, self.a2)

    @property
    def path(self) -> tuple[int, int, int]:
        return (self.a0, self.a1, self.a2)

    @property
    def label(self) -> str:
        return BRANCH_LABELS.get(self.path, "прочее")


def encode_claim(claim, document_source_type: str, time_bucket: str = "unknown") -> ClaimEncoding:
    """Строит ClaimEncoding по claim, типу источника документа и временному бакету."""
    a0 = SOURCE_TYPE_TO_A0.get(document_source_type, 2)
    a1 = CLAIM_STATUS_TO_A1.get(claim.status, 2)
    a2 = TIME_TO_A2.get(time_bucket, 2)
    return ClaimEncoding(claim.claim_id, a0, a1, a2)



def default_time_buckets(claims) -> dict[str, str]:
    """Эвристика: claims из системного журнала — 'during'; правила — 'before';
    заявления после инцидента — 'after'."""
    buckets: dict[str, str] = {}
    for c in claims:
        buckets[c.claim_id] = "unknown"
    # Явные правила (по желанию можно переопределить вручную)
    for c in claims:
        if c.claim_id in {"C23", "C24", "C25", "C26", "C27", "C28"}:
            buckets[c.claim_id] = "before"   # регламент R-04 действует до события
        elif c.claim_id in {"C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08", "C09", "C10"}:
            buckets[c.claim_id] = "during"   # системный журнал фиксирует ход события
        elif c.claim_id in {"C14", "C15", "C16", "C17", "C18", "C19", "C20", "C21", "C22",
                            "C33", "C34", "C35", "C36"}:
            buckets[c.claim_id] = "after"    # показания и переписка после события
        elif c.claim_id in {"C11", "C12", "13".replace("13", "C13")}:
            buckets[c.claim_id] = "after"
        elif c.claim_id in {"C29", "C30", "C31", "C32"}:
            buckets[c.claim_id] = "after"    # описание инцидента — пост-фактум
    return buckets


def group_by_branches(encodings: list[ClaimEncoding]) -> dict[tuple[int, int, int], list[ClaimEncoding]]:
    branches: dict[tuple[int, int, int], list[ClaimEncoding]] = {}
    for e in encodings:
        branches.setdefault(e.path, []).append(e)
    # внутри ветви сортируем по времени (a2), затем по claim_id
    for path in branches:
        branches[path].sort(key=lambda e: (e.a2, e.claim_id))
    return branches