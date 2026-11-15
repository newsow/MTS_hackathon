"""Lossless target conversion and independent parsing of generated fact lines."""
import json

KEYS = ("t", "o", "on", "a", "v", "p", "from", "to")
SYSTEM_LINES = (
    "Извлеки подтвержденные факты из звонка. Один факт — одна строка из 8 полей через |: "
    "номер реплики|тип объекта (service/device/ticket/client/other)|имя объекта|"
    "атрибут (service_state/tariff/ticket_status/action/agreement)|значение|"
    "полярность (1 или -1)|метка начала|метка конца. "
    "Метки: now, d-N, d+N, wd-:пн…вс, wd+:пн…вс, w-1, m-1, far. "
    "Пустая метка конца — факт не закрыт. Не включай неподтвержденные предложения "
    "и отвергнутые догадки. Если фактов нет, ничего не пиши."
)


def to_lines(target_json):
    """Convert references without escaping; reject unrepresentable source fields."""
    facts = json.loads(target_json)
    lines = []
    for fact in facts:
        fields = ["" if fact[k] is None else str(fact[k]) for k in KEYS]
        if any("|" in field or len(field.splitlines()) > 1 or
               any(c in field for c in "\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029") or
               field != field.strip() for field in fields):
            raise ValueError("Target contains a separator, line break or edge whitespace")
        lines.append("|".join(fields))
    return "\n".join(lines)


def from_lines(text, drop_last=False):
    """Return (JSON for assemble(), malformed-line count), preserving order/duplicates."""
    lines = [line for line in text.splitlines() if line.strip()]
    if drop_last and lines:
        lines = lines[:-1]
    facts, bad = [], 0
    for line in lines:
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 8:
            bad += 1
            continue
        t, o, on, a, v, p, start, end = parts
        try:
            t, p = int(t), int(p)
        except ValueError:
            bad += 1
            continue
        if p not in (1, -1) or not start:
            bad += 1
            continue
        facts.append({"t": t, "o": o, "on": on, "a": a, "v": v, "p": p,
                      "from": start, "to": end or None})
    return json.dumps(facts, ensure_ascii=False), bad
