"""CPU/stdlib-only full-corpus codec audit; no model scores are produced."""
import argparse
import statistics
import json
from .common import DATA, provenance, read_jsonl, save_json
from .codec import decode, encode, fact_key
from .evaluate import score_calls


def check(paths):
    result = {"kind": "codec_roundtrip_not_model_quality", "environment": provenance(), "splits": {}}
    for path in paths:
        calls = read_jsonl(path)
        predictions, lengths, original, failures = [], [], [], []
        for c in calls:
            text = encode(c)
            pred, diag = decode(text, c)
            if diag["issues"] or [fact_key(f) for f in c["facts"]] != [fact_key(f) for f in pred["facts"]]:
                failures.append({"call_id": c["call_id"], "diagnostics": diag})
            # Compare equivalence of object identity, even for two identical names.
            mapping = {}
            for g,p in zip(c["facts"], pred["facts"]):
                mapping.setdefault(g["object"]["id"], p["object"]["id"])
                if mapping[g["object"]["id"]] != p["object"]["id"]:
                    failures.append({"call_id": c["call_id"], "reason": "object grouping changed"})
            if len(set(mapping.values())) != len(mapping):
                failures.append({"call_id": c["call_id"], "reason": "objects merged"})
            predictions.append(pred)
            lengths.append(len(text))
            original.append(len(json.dumps(c["facts"], ensure_ascii=False, separators=(",", ":"))))
        result["splits"][str(path)] = {"calls": len(calls), "facts": sum(len(c["facts"]) for c in calls),
            "failures": failures, "median_compact_characters": statistics.median(lengths),
            "median_original_facts_characters": statistics.median(original),
            "roundtrip_metrics": score_calls(calls, predictions)}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="baselines/reports/codec_check.json")
    a = p.parse_args()
    result = check([DATA / "train.jsonl", DATA / "val.jsonl"])
    save_json(a.output, result)
    n = sum(len(s["failures"]) for s in result["splits"].values())
    print(f"Full-corpus codec check: {n} failures. Report: {a.output}")
    if n:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
