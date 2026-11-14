"""Evaluation/prompt helpers from SFT preparation; no training data required.

Only the two helpers used by evaluation and its inference handoff are included.
Splitting, Gold editing and dataset building remain outside this package.
"""
from src.rules.dates import WEEKDAYS, parse_iso


def fact_context(call, fact):
    turn = next(t for t in call["turns"] if t["idx"] == fact["source"]["turn_idx"])
    return turn["text"] + "\n" + (fact["source"].get("quote") or "")


def prompt_for(call):
    anchor = parse_iso(call["started_at"])
    header = f"DATE: {anchor.date().isoformat()} ({WEEKDAYS[anchor.weekday()]})"
    turns = [f"[{t['idx']}] {'O' if t['speaker'] == 'operator' else 'C'}: {t['text']}" for t in call["turns"]]
    return "\n".join([header, *turns])
