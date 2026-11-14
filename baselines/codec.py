"""Compact JSON-array lines. Dates, polarity and object identity are explicit.

O rows: ["O", local_object_index, type, name]
F rows: ["F", turn_idx, attribute_code, local_object_index, value, polarity, from, to]
E row: ["E"] (end of structured answer).
Date: signed day offset, optionally @ plus ISO time; null means unknown/open.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta

from .common import public_call

ATTR = {"ST": "service_state", "TF": "tariff", "TK": "ticket_status", "AC": "action", "AG": "agreement"}
CODES = {v: k for k, v in ATTR.items()}
TYPES = {"service", "device", "ticket", "client", "other"}
VERSION = "array-lines-v1"


def pack_date(value, started_at):
    if value is None:
        return None
    d, anchor = datetime.fromisoformat(value), datetime.fromisoformat(started_at)
    delta = (d.date() - anchor.date()).days
    time = value.split("T", 1)[1] if "T" in value else "00:00:00"
    return str(delta) if time == "00:00:00" else f"{delta}@{time}"


def unpack_date(value, started_at):
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[+-]?\d+(?:@[^@]+)?", value):
        raise ValueError("date must be a day offset string, optionally @time, or null")
    parts = value.split("@", 1)
    day = datetime.fromisoformat(started_at).date() + timedelta(days=int(parts[0]))
    result = day.isoformat() + "T" + (parts[1] if len(parts) == 2 else "00:00:00")
    datetime.fromisoformat(result)
    return result


def encode(call):
    objects, rows = {}, []
    for fact in call["facts"]:
        obj = fact["object"]
        key = obj["id"]
        if key not in objects:
            objects[key] = (len(objects), obj["type"], obj["name"])
            rows.append(["O", *objects[key]])
        elif objects[key][1:] != (obj["type"], obj["name"]):
            raise ValueError(f"Conflicting object identity in {call['call_id']}: {key}")
    # Preserve gold order: the official evaluator is order-sensitive.
    for f in call["facts"]:
        rows.append(["F", f["source"]["turn_idx"], CODES[f["attribute"]], objects[f["object"]["id"]][0],
                     f["value"], f["polarity"], pack_date(f["valid_from"], call["started_at"]),
                     pack_date(f["valid_to"], call["started_at"])])
    rows.append(["E"])
    return "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows)


def decode(text, call):
    call = public_call(call)
    objects, facts, issues = {}, [], []
    turns = {t["idx"]: t for t in call["turns"]}
    ended = False
    for line_num, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            if not isinstance(r, list) or not r:
                raise ValueError("expected a nonempty array")
            if r == ["E"]:
                ended = True
                break
            if r[0] == "O" and len(r) == 4:
                _, oid, typ, name = r
                if type(oid) is not int or oid < 0 or typ not in TYPES or not isinstance(name, str) or not name.strip():
                    raise ValueError("invalid object")
                if oid in objects:
                    raise ValueError("duplicate object index")
                objects[oid] = {"id": f"{call['call_id']}:obj{oid}", "type": typ, "name": name}
            elif r[0] == "F" and len(r) == 8:
                _, turn, attr, oid, value, polarity, start, end = r
                if type(turn) is not int or turn not in turns:
                    raise ValueError("source turn does not exist; no nearest-turn repair")
                if type(oid) is not int or oid not in objects or attr not in ATTR:
                    raise ValueError("unknown object/attribute")
                if not isinstance(value, str) or not value.strip() or type(polarity) is not int or polarity not in (-1, 1):
                    raise ValueError("invalid value/polarity")
                start, end = unpack_date(start, call["started_at"]), unpack_date(end, call["started_at"])
                if start and end and datetime.fromisoformat(end) < datetime.fromisoformat(start):
                    raise ValueError("end precedes start")
                facts.append({"object": dict(objects[oid]), "attribute": ATTR[attr], "value": value,
                              "polarity": polarity, "speaker": turns[turn]["speaker"], "valid_from": start,
                              "valid_to": end, "source": {"turn_idx": turn, "span": None, "quote": None},
                              "confirmed": True})
            else:
                raise ValueError("unknown record or field count")
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            issues.append({"line": line_num, "reason": str(exc), "text": line[:500]})
    if not ended:
        issues.append({"line": None, "reason": "missing end marker", "text": ""})
    return {**call, "facts": facts}, {"issues": issues, "ended": ended, "n_facts": len(facts)}


def fact_key(f):
    """Identity independent of internal account IDs; exact canonical names, no fuzzy repair."""
    return (f["object"]["type"], f["object"]["name"], f["attribute"], f["value"], f["polarity"],
            f.get("valid_from"), f.get("valid_to"), f["source"]["turn_idx"])
