"""Reproduce Q&A evidence without changing the participant package (stdlib only).

Run from any directory: python scripts/audit_qa.py
Results: docs/qa_audit_evidence.json. Synthetic probes are NOT model predictions.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"
spec = importlib.util.spec_from_file_location("case_metrics", DATA / "case_metrics.py")
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)


def read_calls(name):
    return [json.loads(line) for line in (DATA / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def keyed(calls):
    return {c["call_id"]: c for c in calls}


def audit_polarity(calls):
    """Separate an exact gold-value rule from phrase detection in noisy input."""
    phrase = "больше не используется"
    table, attrs, counts, positive_ne = Counter(), Counter(), Counter(), Counter()
    examples = []
    for c in calls:
        turns = {t["idx"]: t for t in c["turns"]}
        dialogue = "\n".join(t["text"] for t in c["turns"]).lower()
        for i, f in enumerate(c["facts"]):
            trigger = f["value"] == phrase
            table[(f["polarity"], trigger)] += 1
            counts["exact_rule_exceptions"] += (f["polarity"] == -1) != trigger
            counts["unexpected_polarity_values"] += f["polarity"] not in (-1, 1)
            if f["polarity"] == 1 and re.search(r"\bне\b", f["value"].lower()):
                positive_ne[f["value"]] += 1
            if f["polarity"] != -1:
                continue
            counts["negative_facts"] += 1
            attrs[f["attribute"]] += 1
            turn = turns.get(f["source"]["turn_idx"])
            text = turn["text"].lower() if turn else ""
            counts["phrase_in_source_turn_case_insensitive"] += phrase in text
            counts["phrase_in_quote_case_insensitive"] += phrase in (f["source"].get("quote") or "").lower()
            counts["phrase_in_dialogue_case_insensitive"] += phrase in dialogue
            if phrase not in text and len(examples) < 3:
                examples.append(sample(c, i))
    return {
        "trigger_exact_gold_value": phrase,
        "contingency_table": [{"polarity": p, "value_equals_trigger": t, "n": table[(p,t)]}
                              for p in (-1, 1) for t in (True, False)],
        "counts": counts, "negative_attributes": attrs,
        "positive_facts_with_word_ne": sum(positive_ne.values()),
        "positive_ne_top_values": positive_ne.most_common(10),
        "negative_without_literal_source_phrase_examples": examples,
        "scope": "Observed gold-label invariant, not a guarantee for hidden test or proof of generator implementation",
    }


def sample(call, index):
    f = call["facts"][index]
    turn = next((t for t in call["turns"] if t["idx"] == f["source"]["turn_idx"]), None)
    return {"call_id": call["call_id"], "fact_index_0based": index,
            "started_at": call["started_at"], "fact": f, "source_turn": turn}


def audit_relations(calls):
    """Structural observations; a mismatch is not automatically a semantic error."""
    counts, multi_attrs = Counter(), Counter()
    examples, series = defaultdict(list), defaultdict(list)
    multi_call_ids = set()

    def example(key, item):
        if len(examples[key]) < 3:
            examples[key].append(item)

    for line, c in enumerate(calls, 1):
        if c.get("series"):
            series[c["series"]["account_id"]].append(c)
        turns = {t["idx"]: t for t in c["turns"]}
        open_groups = defaultdict(list)
        counts["empty_gold_calls"] += not c["facts"]
        for i, f in enumerate(c["facts"]):
            if f["attribute"] in metrics.SINGLE_VALUED and f["polarity"] == 1 and f["valid_to"] is None:
                open_groups[(f["object"]["id"], f["attribute"])].append((i, f))
            if f["valid_to"] is not None and f["valid_to"] == f["valid_from"]:
                counts["zero_duration_facts"] += 1
                counts["zero_duration_" + f["attribute"]] += 1
                example("zero_duration_facts", {"line_1based": line, **sample(c, i)})
            quote = f["source"].get("quote")
            source_turn = turns.get(f["source"]["turn_idx"])
            if quote and source_turn and quote not in source_turn["text"]:
                other = [t for t in c["turns"] if quote in t["text"]]
                if other:
                    counts["quote_absent_from_source_but_exact_elsewhere"] += 1
                    example("quote_absent_from_source_but_exact_elsewhere", {
                        "line_1based": line, **sample(c, i), "exact_quote_turns": other})
        for (oid, attr), fs in open_groups.items():
            if len({f["value"] for _, f in fs}) > 1:
                counts["multiple_open_positive_values_groups"] += 1
                multi_attrs[attr] += 1
                multi_call_ids.add(c["call_id"])
                example("multiple_open_positive_values_groups", {
                    "line_1based": line, "call_id": c["call_id"], "object_id": oid,
                    "attribute": attr, "facts": [{"index_0based": i, "fact": f} for i, f in fs]})
    counts["multiple_open_positive_values_calls"] = len(multi_call_ids)
    counts["series_accounts"] = len(series)
    for aid, group in series.items():
        lengths = {c["series"]["series_len"] for c in group}
        indices = sorted(c["series"]["call_index"] for c in group)
        counts["declared_series_len_differs_from_observed"] += lengths != {len(group)}
        counts["series_first_index_not_zero"] += indices[0] != 0
        counts["series_with_interior_index_gap"] += any(b-a > 1 for a, b in zip(indices, indices[1:]))
        if indices != list(range(len(group))):
            counts["series_indices_not_zero_based_contiguous"] += 1
            example("series_indices_not_zero_based_contiguous", {
                "account_id": aid, "declared_lengths": sorted(lengths),
                "observed_indices": indices, "call_ids": [c["call_id"] for c in group]})
    return {"counts": counts, "multiple_open_groups_by_attribute": multi_attrs,
            "examples": examples,
            "interpretation": "Noncontiguous indices do not prove omitted history; exact quotes in other turns do not rule out a valid paraphrase at the labeled source."}


def audit_state_self(calls):
    """Explain the official state score on gold-as-predictions without editing it."""
    counts, examples, wrong_calls = Counter(), [], set()
    for line, c in enumerate(calls, 1):
        by_key = {}
        for f in c["facts"]:
            if f["attribute"] in metrics.SINGLE_VALUED and f["valid_to"] is None:
                key = (f["object"]["id"], f["attribute"])
                if key not in by_key or f["valid_from"] > by_key[key]["valid_from"]:
                    by_key[key] = f
        for (oid, attr), gold in by_key.items():
            counts["total"] += 1
            cands = [f for f in c["facts"] if f["attribute"] == attr and f["valid_to"] is None]
            chosen = max(cands, key=lambda f: f["valid_from"] or "")
            if metrics._value_sim(gold["value"], chosen["value"]) >= metrics.VALUE_SIM:
                counts["correct"] += 1
            else:
                counts["incorrect"] += 1
                counts["incorrect_with_different_object_id"] += oid != chosen["object"]["id"]
                wrong_calls.add(c["call_id"])
                if len(examples) < 3:
                    examples.append({"line_1based": line, "call_id": c["call_id"],
                                     "gold_state": gold, "chosen_state": chosen})
    counts["calls_with_incorrect_states"] = len(wrong_calls)
    return {"counts": counts, "examples": examples}


def audit(calls, catalog):
    counts = Counter()
    examples = defaultdict(list)
    attrs = Counter()
    exact = Counter()
    categories = Counter()
    noise = Counter()
    types = Counter()
    confirmed = Counter()
    action_speakers = Counter()
    catalog_values = {s for values in catalog.values() for s in values if isinstance(s, str)}
    # Analytical partition only; not an official annotation category.
    def in_catalog(value):
        return value in catalog_values or value.removesuffix(" — не помогло") in catalog_values
    def record(key, c, i):
        counts[key] += 1
        if len(examples[key]) < 3:
            examples[key].append(sample(c, i))
    for c in calls:
        noise[str(c.get("noise_level"))] += 1
        counts["calls_in_series"] += bool(c.get("series"))
        turns = {t["idx"]: t for t in c["turns"]}
        open_objects = defaultdict(set)
        open_attributes = Counter()
        for i, f in enumerate(c["facts"]):
            counts["facts"] += 1
            attrs[f["attribute"]] += 1
            if f["attribute"] == "action":
                action_speakers[f["speaker"]] += 1
            exact[f["attribute"]] += f["value"] in catalog_values
            types[f["object"]["type"]] += 1
            confirmed[str(f.get("confirmed", "MISSING"))] += 1
            group = "catalog_or_action_suffix" if in_catalog(f["value"]) else "free"
            categories[group] += 1
            categories[group + "_start_equals_call"] += f["valid_from"] == c["started_at"]
            counts["start_equals_call"] += f["valid_from"] == c["started_at"]
            if f["valid_to"] is not None:
                counts["closed"] += 1
                if f["valid_to"] < f["valid_from"]:
                    record("end_before_start", c, i)
            if f["attribute"] in metrics.SINGLE_VALUED and f["valid_to"] is None:
                open_objects[f["attribute"]].add(f["object"]["id"])
                open_attributes[f["attribute"]] += 1
            if f["object"]["type"] not in {"service", "device", "ticket", "client"}:
                record("undocumented_object_type", c, i)
            if f["object"]["name"] == f["object"]["id"]:
                record("object_name_equals_id", c, i)
            if f["polarity"] < 0:
                record("negative", c, i)
                if f["speaker"] != "client":
                    record("negative_nonclient_speaker", c, i)
            if (f["polarity"] < 0) != (f["value"] == "больше не используется"):
                record("polarity_value_rule_exception", c, i)
            src = f["source"]
            turn = turns.get(src["turn_idx"])
            if turn is None:
                record("missing_source_turn", c, i)
                continue
            if turn["speaker"] != f["speaker"]:
                record("speaker_mismatch", c, i)
            quote, span = src.get("quote"), src.get("span")
            if quote is not None:
                counts["quote_present"] += 1
                if quote in turn["text"]:
                    counts["quote_substring"] += 1
                else:
                    record("quote_not_substring", c, i)
            if span is not None:
                counts["span_present"] += 1
                if not 0 <= span[0] <= span[1] <= len(turn["text"]):
                    record("span_out_of_bounds", c, i)
                if quote is not None:
                    counts["span_and_quote_present"] += 1
                    if turn["text"][span[0]:span[1]] == quote:
                        counts["span_slice_equals_quote"] += 1
            delta = (datetime.fromisoformat(f["valid_from"]) - datetime.fromisoformat(c["started_at"])).days
            if delta < -60:
                record("start_over_60_days_before_call", c, i)
        counts["calls_multiple_objects_same_open_attribute"] += any(len(v) > 1 for v in open_objects.values())
        counts["calls_multiple_facts_same_open_attribute"] += any(v > 1 for v in open_attributes.values())
    return {"n_calls": len(calls), "duplicate_call_ids": len(calls)-len(keyed(calls)),
            "counts": counts, "attributes": attrs, "exact_catalog_values": exact,
            "analytical_groups": categories, "object_types": types,
            "confirmed": confirmed, "action_speakers": action_speakers,
            "noise_levels": noise, "examples": examples}


def fact(name="домашний интернет", value="работает нормально", date="2026-05-01T00:00:00", turn=0):
    return {"object": {"id": "obj1", "type": "service", "name": name},
            "attribute": "service_state", "value": value, "polarity": 1,
            "valid_from": date, "valid_to": None, "source": {"turn_idx": turn}}


def evaluate_facts(g, p):
    return metrics.evaluate({"probe": {"facts": g}}, {"probe": {"facts": p}})


def probes():
    g = fact()
    unrelated = fact(name="телевидение")
    wrong_sign = copy.deepcopy(g)
    wrong_sign["polarity"] = -1
    old = fact(date="2026-05-01T00:00:00", turn=0)
    old["valid_to"] = "2026-05-02T00:00:00"
    new = fact(date="2026-05-03T00:00:00", turn=1)
    span_g, span_p = copy.deepcopy(g), copy.deepcopy(g)
    span_g["source"]["span"] = [10, 20]
    span_p["source"]["span"] = [0, 1000]
    ignored = copy.deepcopy(g)
    ignored["object"].update(id="wrong", type="wrong")
    ignored["speaker"] = "wrong"
    ignored["confirmed"] = False
    ignored["source"]["quote"] = "not in the transcript"
    return {
        "unrelated_object": evaluate_facts([g], [unrelated]),
        "wrong_polarity_state": evaluate_facts([g], [wrong_sign]),
        "ignored_fields": evaluate_facts([g], [ignored]),
        "correct_order_repeated_fact": evaluate_facts([old, new], [old, new]),
        "reversed_order_repeated_fact": evaluate_facts([old, new], [new, old]),
        "out_of_bounds_span_overlap": evaluate_facts([span_g], [span_p]),
        "null_span": evaluate_facts([span_g], [g]),
        "empty_prediction": evaluate_facts([g], []),
    }


def main():
    train, val, pred = (read_calls(n) for n in ("train.jsonl", "val.jsonl", "baseline_pred.jsonl"))
    catalog = json.loads((DATA / "catalog.json").read_text(encoding="utf-8"))
    provided = json.loads((DATA / "baseline_metrics.json").read_text(encoding="utf-8"))
    actual = metrics.evaluate(keyed(val), keyed(pred))
    # Oracle diagnostics use gold labels; never report these as model quality.
    subset = copy.deepcopy(val)
    for c in subset:
        c["facts"] = c["facts"][:1]
    reversed_gold = copy.deepcopy(val)
    for c in reversed_gold:
        c["facts"].reverse()
    files = sorted(DATA.iterdir()) + sorted((ROOT / "docs").glob("*.pdf"))
    evidence = {
        "purpose": "Q&A audit; synthetic/oracle probes are not trained model results",
        "sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()},
        "baseline_provided": provided, "baseline_recomputed": actual,
        "baseline_delta_actual_minus_provided": {k: round(actual[k]-provided[k], 4) for k in actual if isinstance(actual[k], (int,float)) and isinstance(provided.get(k), (int,float))},
        "gold_self": metrics.evaluate(keyed(val), keyed(val)),
        "gold_reversed_fact_order": metrics.evaluate(keyed(val), keyed(reversed_gold)),
        "oracle_first_fact_only": metrics.evaluate(keyed(val), keyed(subset)),
        "synthetic_probes": probes(),
        "train": audit(train, catalog), "val": audit(val, catalog),
        "polarity_analysis": {"train": audit_polarity(train), "val": audit_polarity(val)},
        "relation_analysis": {"train": audit_relations(train), "val": audit_relations(val)},
        "state_self_diagnostics": audit_state_self(val),
        "baseline_call_ids_equal_val": set(keyed(val)) == set(keyed(pred)),
        "train_val_call_id_overlap": sorted(set(keyed(train)) & set(keyed(val))),
        "catalog_sizes": {k: len(v) for k,v in catalog.items()},
        "semantic_examples_for_manual_review": [
            {"val_line_1based": i, "call": c} for i,c in enumerate(val, 1)
            if c["call_id"] in {"u2027_00006:call0000", "u2027_00009:call0000"}
        ],
    }
    target = ROOT / "docs" / "qa_audit_evidence.json"
    target.write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: evidence[k] for k in ("baseline_recomputed", "baseline_delta_actual_minus_provided", "gold_self", "oracle_first_fact_only", "synthetic_probes")}, ensure_ascii=False, indent=2))
    for split in ("train", "val"):
        print(split, json.dumps({k:v for k,v in evidence[split].items() if k != "examples"}, ensure_ascii=False))
    print("Evidence:", target)


if __name__ == "__main__":
    main()
