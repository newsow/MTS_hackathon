"""Read-only audit of the supplied corpus and scorer; stdlib only.

Run from the repository root: python3 research/audit_data.py
The JSON printed to stdout contains observations, not corrected labels.
"""
from collections import Counter
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"
spec = importlib.util.spec_from_file_location("case_metrics", DATA / "case_metrics.py")
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)
catalog = json.loads((DATA / "catalog.json").read_text())
mapping = {"service_state": "symptoms", "tariff": "tariffs", "action": "actions",
           "agreement": "agreements", "ticket_status": "statuses"}


def read(name):
    return [json.loads(line) for line in (DATA / name).read_text().splitlines() if line]


def quantiles(values):
    values = sorted(values)
    return {"min": values[0], "median": statistics.median(values),
            "p90": values[int(.9 * (len(values) - 1))], "max": values[-1]}


def audit(calls):
    facts = [f for c in calls for f in c["facts"]]
    quote_count = quote_exact = quote_in_turn = span_count = invalid_sources = 0
    invalid_span_bounds = span_quote_exact = span_and_quote = 0
    future_dates = same_day_dates = closed = name_not_in_text = 0
    off_catalog = Counter()
    by_attribute = Counter()
    examples = []
    for c in calls:
        turns = {t["idx"]: t for t in c["turns"]}
        whole_text = " ".join(t["text"] for t in c["turns"]).lower()
        for f in c["facts"]:
            by_attribute[f["attribute"]] += 1
            if f["value"] not in catalog[mapping[f["attribute"]]]:
                off_catalog[f["attribute"]] += 1
                if len(examples) < 12:
                    examples.append({"call_id": c["call_id"], "attribute": f["attribute"],
                                     "value": f["value"]})
            source = f.get("source") or {}
            t = turns.get(source.get("turn_idx"))
            if not t:
                invalid_sources += 1
            quote = source.get("quote")
            if quote:
                quote_count += 1
                quote_exact += int(bool(t and quote == t["text"]))
                quote_in_turn += int(bool(t and quote in t["text"]))
            span = source.get("span")
            span_count += int(span is not None)
            if span is not None:
                bounds_ok = bool(t and len(span) == 2 and 0 <= span[0] < span[1] <= len(t["text"]))
                invalid_span_bounds += int(not bounds_ok)
                if quote:
                    span_and_quote += 1
                    span_quote_exact += int(bool(bounds_ok and t["text"][span[0]:span[1]] == quote))
            date = f.get("valid_from")
            if date:
                future_dates += int(date[:10] > c["started_at"][:10])
                same_day_dates += int(date[:10] == c["started_at"][:10])
            closed += int(f.get("valid_to") is not None)
            name_not_in_text += int(f["object"]["name"].lower() not in whole_text)
    return {"calls": len(calls), "facts": len(facts),
            "facts_per_call": quantiles([len(c["facts"]) for c in calls]),
            "turns_per_call": quantiles([len(c["turns"]) for c in calls]),
            "characters_per_call": quantiles([sum(len(t["text"]) for t in c["turns"]) for c in calls]),
            "empty_fact_calls": sum(not c["facts"] for c in calls),
            "attribute_counts": dict(by_attribute), "off_catalog_by_attribute": dict(off_catalog),
            "off_catalog_examples": examples,
            "polarity": dict(Counter(str(f.get("polarity")) for f in facts)),
            "speaker": dict(Counter(f.get("speaker") for f in facts)),
            "object_type": dict(Counter(f["object"].get("type") for f in facts)),
            "noise_levels": dict(Counter(str(c.get("noise_level")) for c in calls)),
            "calls_with_series": sum(c.get("series") is not None for c in calls),
            "invalid_source_turns": invalid_sources, "non_null_spans": span_count,
            "spans_with_invalid_bounds": invalid_span_bounds,
            "spans_with_quote": span_and_quote, "span_slice_equals_quote": span_quote_exact,
            "non_null_quotes": quote_count, "quotes_exact_whole_turn": quote_exact,
            "quotes_substring_of_source_turn": quote_in_turn,
            "valid_from_same_day_as_call": same_day_dates,
            "valid_from_after_call_day": future_dates,
            "facts_with_valid_to": closed,
            "object_name_not_literal_in_any_turn": name_not_in_text}


train, val, pred = read("train.jsonl"), read("val.jsonl"), read("baseline_pred.jsonl")
gold_by_id = {c["call_id"]: c for c in val}
pred_by_id = {c["call_id"]: c for c in pred}
train_ids = {c["call_id"] for c in train}
val_ids = {c["call_id"] for c in val}
train_accounts = {c["call_id"].split(":")[0] for c in train}
val_accounts = {c["call_id"].split(":")[0] for c in val}
train_texts = {tuple(t["text"] for t in c["turns"]) for c in train}
per_attribute = {}
for attr in mapping:
    g = copy.deepcopy(gold_by_id)
    p = copy.deepcopy(pred_by_id)
    for c in g.values():
        c["facts"] = [f for f in c["facts"] if f["attribute"] == attr]
    for c in p.values():
        c["facts"] = [f for f in c["facts"] if f.get("attribute") == attr]
    per_attribute[attr] = metrics.evaluate(g, p)

# Minimal examples exposing implementation semantics without changing the scorer.
fact = {"object": {"id": "a", "name": "домашний интернет"}, "attribute": "service_state",
        "value": "работает нормально", "polarity": 1,
        "valid_from": "2026-05-01T00:00:00", "valid_to": None,
        "source": {"turn_idx": 1, "span": None}}
wrong_object = copy.deepcopy(fact)
wrong_object["object"] = {"id": "b", "name": "другая услуга"}
toy_gold = {"toy": {"facts": [fact]}}
toy_pred = {"toy": {"facts": [wrong_object]}}
toy_results = metrics.evaluate(toy_gold, toy_pred)
partial_gold = {"toy": {"facts": [fact, {**fact, "attribute": "action", "value": "замена кабеля"}]}}
partial_pred = {"toy": {"facts": [fact]}}
partial_results = metrics.evaluate(partial_gold, partial_pred)

out = {"train": audit(train), "val": audit(val),
       "source_sha256": {name: hashlib.sha256((DATA / name).read_bytes()).hexdigest()
                         for name in ("case_metrics.py", "train.jsonl", "val.jsonl",
                                      "baseline_pred.jsonl", "baseline_metrics.json")},
       "baseline_metrics_file": json.loads((DATA / "baseline_metrics.json").read_text()),
       "split_overlap": {"call_ids": len(train_ids & val_ids),
                         "account_ids": len(train_accounts & val_accounts),
                         "identical_full_dialogues": sum(tuple(t["text"] for t in c["turns"]) in train_texts for c in val)},
       "recomputed_baseline": metrics.evaluate(gold_by_id, pred_by_id),
       "baseline_by_attribute": per_attribute,
       "scorer_semantics_toy": {"wrong_object_name": toy_results,
                                 "one_of_two_facts_retrieved": partial_results},
       "catalog_sizes": {k: len(v) for k, v in catalog.items()}}
print(json.dumps(out, ensure_ascii=False, indent=2))
