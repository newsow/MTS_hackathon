"""Official metrics unchanged + explicitly separate exact diagnostics."""
from __future__ import annotations
import argparse
import importlib.util
from collections import Counter
from pathlib import Path
from .common import DATA, read_jsonl, save_json, sha256


def official_module():
    path = DATA / "case_metrics.py"
    spec = importlib.util.spec_from_file_location("official_case_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _canonical(value):
    return " ".join(value.casefold().replace("ё", "е").split())


def _key(f, dates=False, source=False):
    k = (f["object"].get("type", ""), _canonical(f["object"]["name"]), f["attribute"],
         _canonical(f["value"]), f.get("polarity", 1))
    if dates:
        k += tuple(v[:10] if v else None for v in (f.get("valid_from"), f.get("valid_to")))
    if source:
        k += (f.get("source", {}).get("turn_idx"),)
    return k


def _prf(hits, ng, np):
    precision = hits / np if np else 0.0
    recall = hits / ng if ng else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2*precision*recall/(precision+recall) if precision+recall else 0.0}


def score_calls(gold, pred):
    gd, pd = {c["call_id"]: c for c in gold}, {c["call_id"]: c for c in pred}
    if len(gd) != len(gold) or len(pd) != len(pred) or set(gd) != set(pd):
        raise ValueError("Evaluation requires identical, unique call_id sets")
    official = official_module()
    result = {"official": official.evaluate(gd, pd), "diagnostic_exact": {}, "by_attribute": {},
              "official_evaluator_sha256": sha256(DATA / "case_metrics.py")}
    ng, np = sum(len(c["facts"]) for c in gold), sum(len(c["facts"]) for c in pred)
    for name, dates, source in (("fact", False, False), ("temporal", True, False), ("grounded", True, True)):
        hits = 0
        for cid in gd:
            g = Counter(_key(f, dates, source) for f in gd[cid]["facts"])
            p = Counter(_key(f, dates, source) for f in pd[cid]["facts"])
            hits += sum((g & p).values())
        result["diagnostic_exact"].update({f"{name}_{k}": v for k,v in _prf(hits, ng, np).items()})
    for attr in ("service_state", "tariff", "ticket_status", "action", "agreement"):
        g = {cid: {"facts": [f for f in c["facts"] if f["attribute"] == attr]} for cid,c in gd.items()}
        p = {cid: {"facts": [f for f in c["facts"] if f["attribute"] == attr]} for cid,c in pd.items()}
        result["by_attribute"][attr] = official.evaluate(g, p)
    fp, fr = result["official"]["fact_precision"], result["official"]["fact_recall"]
    result["official"]["fact_f1_derived_from_rounded_pr"] = 2*fp*fr/(fp+fr) if fp+fr else 0.0
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--allow-partial", action="store_true", help="Score only predicted call IDs, explicitly report coverage")
    a = p.parse_args()
    gold, pred = read_jsonl(a.gold), read_jsonl(a.pred)
    ids = {c["call_id"] for c in pred}
    if not ids or ids - {c["call_id"] for c in gold}:
        raise ValueError("Empty predictions or unknown prediction call IDs")
    total = len(gold)
    if a.allow_partial:
        gold = [c for c in gold if c["call_id"] in ids]
    result = score_calls(gold, pred)
    result["coverage"] = {"scored_calls": len(gold), "source_gold_calls": total, "partial": len(gold) != total}
    result["files"] = {"gold_sha256": sha256(a.gold), "pred_sha256": sha256(a.pred)}
    save_json(a.output, result)
    print(result["official"])


if __name__ == "__main__":
    main()
