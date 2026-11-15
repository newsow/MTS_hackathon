"""Error analysis of saved answers (Emil's or fast pipeline), partial files allowed.

python -m fast.analyze runs/R2_dev/dev_raw_predictions.jsonl --split dev
python -m fast.analyze /srv/mlteam/artifacts/R3_lora_v2_fast/val_raw_predictions.jsonl --split val

Prints official metrics on the calls present, a breakdown by attribute and by
catalog / free-form facts, a what-if without free-form facts, date errors by label type,
and empty answers. Stdlib only.
"""
import argparse
import collections as C
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs/data"))
import case_metrics as M  # noqa: E402
if hasattr(M, "load_catalog"):
    M.load_catalog(str(ROOT / "docs/data/val.jsonl"))


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def label_kind(label):
    if label is None:
        return "null"
    for prefix, name in (("wd-", "wd-"), ("wd+", "wd+"), ("d+", "d+N"), ("d-", "d-N")):
        if label.startswith(prefix):
            return name
    return label


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("--split", choices=["dev", "val"], default="val")
    args = p.parse_args(argv)
    raw = load(args.raw)
    gold_file = ROOT / ("docs/data/val.jsonl" if args.split == "val" else "docs/data/train.jsonl")
    sft_file = ROOT / ("data_dirty/val.jsonl" if args.split == "val" else "data_dirty/train_dev.jsonl")
    gold_all = {c["call_id"]: c for c in load(gold_file)}
    sft = {r["call_id"]: r for r in load(sft_file)}
    catalog = json.load(open(ROOT / "docs/data/catalog.json", encoding="utf-8"))
    names = {v.lower() for values in catalog.values() for v in values}
    def is_catalog(value):
        v = value.lower().strip()
        return v in names or v.split(" — ", 1)[0] in names

    ids = [r["call_id"] for r in raw]
    gold = {i: gold_all[i] for i in ids}
    pred = {r["call_id"]: r["prediction"] for r in raw}

    def report(title, predictions):
        m = M.evaluate(gold, predictions)
        P, R = m["fact_precision"], m["fact_recall"]
        f1 = 2 * P * R / (P + R) if P + R else 0
        t = m["temporal_recall"]
        print(f"  {title:30} P {P:.3f}  R {R:.3f}  F1 {f1:.3f}  temporal {t if t is None else round(t, 3)}"
              f"  state {m['state_accuracy']:.3f}  grounding {m['grounding_turn']}  pred {m['n_pred_facts']}/{m['n_gold_facts']}")
        return m

    print(f"=== {args.raw} ({len(raw)} calls, split {args.split})")
    report("official, as is", pred)
    only_catalog = {i: dict(c, facts=[f for f in c["facts"] if is_catalog(f["value"])]) for i, c in pred.items()}
    report("what-if: catalog facts only", only_catalog)

    matched = [(i, g, q) for i in ids for g, q, _ in M.match_facts(gold[i]["facts"], pred[i]["facts"])]
    def dates_ok(g, q):
        return M._day(g["valid_from"]) == M._day(q.get("valid_from")) and M._day(g["valid_to"]) == M._day(q.get("valid_to"))
    n_gold = sum(len(gold[i]["facts"]) for i in ids)
    print(f"  dated facts / all gold        {sum(dates_ok(g, q) for _, g, q in matched) / max(1, n_gold):.3f}")

    print("\n=== by attribute: gold  pred  matched   P     R     dates-ok among matched")
    ga = C.Counter(f["attribute"] for i in ids for f in gold[i]["facts"])
    pa = C.Counter(f["attribute"] for i in ids for f in pred[i]["facts"])
    ma = C.Counter(g["attribute"] for _, g, _ in matched)
    da = C.Counter(g["attribute"] for _, g, q in matched if dates_ok(g, q))
    for a, n in ga.most_common():
        print(f"  {a:14} {n:5} {pa[a]:5} {ma[a]:7}   {ma[a] / max(pa[a], 1):.2f}  {ma[a] / n:.2f}  {da[a] / max(ma[a], 1):.2f}")

    print("\n=== catalog vs free-form facts: gold  pred  matched   P     R")
    kind = lambda f: "catalog" if is_catalog(f["value"]) else "free"
    gk = C.Counter(kind(f) for i in ids for f in gold[i]["facts"])
    pk = C.Counter(kind(f) for i in ids for f in pred[i]["facts"])
    mk = C.Counter(kind(g) for _, g, _ in matched)
    for k in ("catalog", "free"):
        print(f"  {k:8} {gk[k]:5} {pk[k]:5} {mk[k]:7}   {mk[k] / max(pk[k], 1):.2f}  {mk[k] / max(gk[k], 1):.2f}")

    labels = {}
    for i in ids:
        for f in json.loads(sft[i]["target"]):
            labels[(i, f["t"], f["a"], f["v"])] = f["from"]
    day = lambda s: dt.date.fromisoformat(s[:10])
    wrong_from, total_kind, size, wrong_to = C.Counter(), C.Counter(), C.Counter(), C.Counter()
    for i, g, q in matched:
        k = label_kind(labels.get((i, g["source"]["turn_idx"], g["attribute"], g["value"]), "?"))
        total_kind[k] += 1
        if M._day(g["valid_from"]) != M._day(q.get("valid_from")):
            wrong_from[k] += 1
            e = abs((day(q["valid_from"]) - day(g["valid_from"])).days)
            size["1-2 days" if e <= 2 else "3-7 days" if e <= 7 else "more"] += 1
        if M._day(g["valid_to"]) != M._day(q.get("valid_to")):
            gv, qv = g.get("valid_to"), q.get("valid_to")
            wrong_to["gold open, pred closed" if gv is None else "gold closed, pred open" if qv is None else "both closed, day differs"] += 1
    print("\n=== dates among matched facts")
    print(f"  wrong valid_from: {sum(wrong_from.values())}  by size {dict(size)}")
    print("  wrong valid_from by gold label: " + ", ".join(f"{k} {wrong_from[k]}/{n}" for k, n in total_kind.most_common()))
    print(f"  wrong valid_to: {sum(wrong_to.values())}  {dict(wrong_to)}")

    empty = [r for r in raw if not r["prediction"]["facts"]]
    missed = sum(len(gold[r["call_id"]]["facts"]) for r in empty)
    print(f"\n=== empty answers: {len(empty)} (gold also empty: {sum(not gold[r['call_id']]['facts'] for r in empty)},"
          f" gold facts lost in them: {missed})")
    print(f"=== parse errors {sum(r['parse_error'] is not None for r in raw)}, token-limit hits "
          f"{sum(bool(r['hit_token_limit']) for r in raw)}, seconds per call "
          f"{sum(r['generation_seconds'] for r in raw) / len(raw):.1f}")


if __name__ == "__main__":
    main()
