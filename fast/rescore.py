"""Rescore saved raw predictions (Emil's or fast) with and without JSON salvage.

Works on any *_raw_predictions.jsonl from training/train_lora.py or fast/train.py, so the
first LoRA runs can be compared with the salvage rule without regenerating anything.

python -m fast.rescore /srv/mlteam/artifacts/1114_1132_lora_v2_seed42/val_raw_predictions.jsonl
python -m fast.rescore .../dev_step_000233/dev_raw_predictions.jsonl --split dev
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast.salvage import salvage
from src.rules.assemble import assemble
from training.data import index, read_jsonl, score, without_gold, write_json


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("--split", choices=["val", "dev"], default="val")
    p.add_argument("--json", type=Path, help="Write the comparison here")
    args = p.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    gold_all = index(read_jsonl(root / "docs/data/val.jsonl") if args.split == "val"
                     else read_jsonl(root / "docs/data/train.jsonl"))
    records = read_jsonl(args.raw)
    gold = [gold_all[r["call_id"]] for r in records]
    calls = {c["call_id"]: without_gold(c) for c in gold}
    plain, fixed, counts = [], [], {"ok": 0, "salvaged": 0, "empty": 0}
    for r in records:
        plain.append(assemble(calls[r["call_id"]], r["text"]))
        text, status = salvage(r["text"])
        counts[status] += 1
        fixed.append(assemble(calls[r["call_id"]], text))
    result = {"calls": len(records), "salvage_status": counts,
              "without_salvage": score(gold, plain), "with_salvage": score(gold, fixed)}
    for name in ("without_salvage", "with_salvage"):
        o = result[name]["official"]
        print(f"{name:16} " + "  ".join(f"{k}={o[k]}" for k in
              ("n_pred_facts", "fact_precision", "fact_recall", "temporal_recall", "state_accuracy")))
    print(f"salvage status: {counts}")
    if args.json:
        write_json(args.json, result)


if __name__ == "__main__":
    main()
