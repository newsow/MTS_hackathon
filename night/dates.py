"""Day-level date labels. Only the standard library is required.

Prefer a contextual label only when it represents the Gold day exactly.
Otherwise retain the exact d±N label. The intentional lossy exception is far:
unanchored dates at least 60 days old share a fixed offset calibrated on train_fit.
No dates, quotes, speakers, or facts in the source corpus are corrected.
"""
from calendar import monthrange
from datetime import datetime, timedelta
import re

WEEKDAYS = ("пн", "вт", "ср", "чт", "пт", "сб", "вс")
WEEK_PATTERNS = (r"понедельник\w*", r"вторник\w*", r"сред[ауые]", r"четверг\w*",
                 r"пятниц\w*", r"суббот\w*", r"воскресень\w*")
FAR_DAYS = 235  # Rechecked against train_fit by prepare.py; never fitted on val/dev.
FAR_THRESHOLD = 60
POLICY_VERSION = "day-labels-v1"


def parse_iso(value: str) -> datetime:
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?", value
    ):
        raise ValueError("Expected ISO datetime with a time component")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def has_precise_far_anchor(started_at: str, value_iso: str, context: str) -> bool:
    """Conservative recognition of an explicit ISO day or exact numeric day offset."""
    value, anchor = parse_iso(value_iso), parse_iso(started_at)
    age = (anchor.date() - value.date()).days
    if re.search(r"(?<!\d)" + re.escape(value.date().isoformat()) + r"(?!\d)", context):
        return True
    return any(int(n) == age for n in re.findall(r"\b(\d+)\s+(?:дней|дня|день)\s+назад\b", context.lower()))


def date_to_label(started_at: str, value_iso: str, context: str) -> str:
    anchor, value = parse_iso(started_at), parse_iso(value_iso)
    delta = (value.date() - anchor.date()).days
    if delta == 0:
        return "now"
    if delta <= -FAR_THRESHOLD and not has_precise_far_anchor(started_at, value_iso, context):
        return "far"
    text = context.lower().replace("ё", "е")
    # A weekday mention may refer to a different event in the same turn.
    # Never force it onto this endpoint if the resulting date contradicts Gold.
    for index, pattern in enumerate(WEEK_PATTERNS):
        if re.search(r"\b(?:" + pattern + r")\b", text):
            label = f"wd{'+' if delta > 0 else '-'}:{WEEKDAYS[index]}"
            if label_to_date(label, started_at)[:10] == value_iso[:10]:
                return label
    if "недел" in text and delta == -7:
        return "w-1"
    if "месяц" in text and label_to_date("m-1", started_at)[:10] == value_iso[:10]:
        return "m-1"
    return f"d{delta:+d}"


def label_to_date(label: str, started_at: str) -> str:
    """Strict past/future weekdays; preserve the anchor time and timezone."""
    anchor = parse_iso(started_at)
    if not isinstance(label, str):
        raise ValueError("Date label must be a string")
    if label == "now":
        result = anchor
    elif label == "far":
        result = anchor - timedelta(days=FAR_DAYS)
    elif label == "w-1":
        result = anchor - timedelta(days=7)
    elif label == "m-1":
        year, month = (anchor.year, anchor.month - 1) if anchor.month > 1 else (anchor.year - 1, 12)
        result = anchor.replace(year=year, month=month, day=min(anchor.day, monthrange(year, month)[1]))
    elif re.fullmatch(r"d[+-][1-9]\d*", label):
        result = anchor + timedelta(days=int(label[1:]))
    elif re.fullmatch(r"wd[+-]:(?:пн|вт|ср|чт|пт|сб|вс)", label):
        weekday = WEEKDAYS.index(label[4:])
        if label[2] == "+":
            delta = (weekday - anchor.weekday()) % 7 or 7
        else:
            delta = -((anchor.weekday() - weekday) % 7 or 7)
        result = anchor + timedelta(days=delta)
    else:
        raise ValueError(f"Unsupported date label: {label!r}")
    return result.isoformat()
