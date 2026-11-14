"""Reconstruct predictions without consulting call['facts'] (inference safe)."""
from copy import deepcopy
import hashlib
import json

from src.rules.dates import label_to_date, parse_iso

TYPES = {"service", "device", "ticket", "client", "other"}
ATTRIBUTES = {"service_state", "tariff", "ticket_status", "action", "agreement"}
KEYS = {"t", "o", "on", "a", "v", "p", "from", "to"}


def assemble(call: dict, target_json: str) -> dict:
    result = {key: deepcopy(value) for key, value in call.items() if key != "facts"}
    result["facts"] = []
    turns = {t["idx"]: t for t in call.get("turns", []) if isinstance(t, dict) and type(t.get("idx")) is int}
    try:
        target = json.loads(target_json)
        parse_iso(call["started_at"])
    except (ValueError, TypeError, KeyError):
        return result
    if not isinstance(target, list):
        return result
    account = (call.get("series") or {}).get("account_id", call.get("call_id", "prediction"))
    for item in target:
        if not isinstance(item, dict) or not KEYS <= item.keys():
            continue
        if type(item["t"]) is not int or item["t"] not in turns:
            continue
        if any(not isinstance(item[k], str) for k in ("o", "on", "a", "v", "from")):
            continue
        if item["o"] not in TYPES or item["a"] not in ATTRIBUTES or not item["on"].strip() or not item["v"].strip():
            continue
        if type(item["p"]) is not int or item["p"] not in (-1, 1):
            continue
        speaker = turns[item["t"]].get("speaker")
        if speaker not in {"operator", "client"}:
            continue
        try:
            start = label_to_date(item["from"], call["started_at"])
            end = label_to_date(item["to"], call["started_at"]) if item["to"] is not None else None
            if end is not None and parse_iso(end) < parse_iso(start):
                continue
        except (ValueError, TypeError, OverflowError):
            continue
        identity = json.dumps([item["o"], item["on"]], ensure_ascii=False, separators=(",", ":"))
        oid = f"{account}:pred:{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:16]}"
        result["facts"].append({
            "object": {"id": oid, "type": item["o"], "name": item["on"]},
            "attribute": item["a"], "value": item["v"], "polarity": item["p"],
            "speaker": speaker, "valid_from": start, "valid_to": end,
            "source": {"turn_idx": item["t"], "span": None, "quote": None},
        })
    return result
