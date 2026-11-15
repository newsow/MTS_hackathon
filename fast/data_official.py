"""Official v2.1 mode: train on data_v4, select and evaluate against the OFFICIAL package gold.

Gold:     docs/data/official_v2_1/{train,val}.jsonl  (organizers' package v2.1, checksums in CHECKSUMS.txt;
          re-grounded turns, id-like object names emptied, phones masked — the same fixes as data_v3)
Train:    data_v4/train_fit.jsonl  (4 048 rows = the 3 732 data_v3 rows unchanged + 316 state-synthetic rows)
Dev/val:  data_v3/train_dev.jsonl, data_v3/val.jsonl  (prompts match the official gold turns exactly)

Returns the same (data, manifest) shape as training.data.preflight, so fast.train can use either path.
"""
import hashlib
import json

from fast.data_v3 import fix_target
from src.rules.assemble import assemble
from training.data import METRICS, index, read_jsonl, score, without_gold

PATHS = {"v4": "data_v4/train_fit.jsonl", "v3_fit": "data_v3/train_fit.jsonl",
         "dev": "data_v3/train_dev.jsonl", "val": "data_v3/val.jsonl",
         "gold_train": "docs/data/official_v2_1/train.jsonl", "gold_val": "docs/data/official_v2_1/val.jsonl"}
EXPECTED_ROWS = {"v4": 4048, "v3_fit": 3732, "dev": 194, "val": 383, "gold_train": 3926, "gold_val": 383}


def _turn_lines(call):
    return [f"[{t['idx']}] {'O' if t['speaker'] == 'operator' else 'C'}: {t['text']}" for t in call["turns"]]


def load_official(root):
    data = {k: read_jsonl(root / v) for k, v in PATHS.items()}
    for key, n in EXPECTED_ROWS.items():
        if len(data[key]) != n:
            raise ValueError(f"Unexpected {key} size: {len(data[key])}, expected {n}")
    for key in ("v4", "dev", "val", "gold_train", "gold_val"):
        index(data[key])  # duplicate call_id check
    gt, gv = index(data["gold_train"]), index(data["gold_val"])
    v3 = index(data["v3_fit"])
    real = [r for r in data["v4"] if r["call_id"] in gt]
    synthetic = [r for r in data["v4"] if r["call_id"] not in gt and r["call_id"] not in gv]
    if len(real) != 3732 or len(synthetic) != 316 or len(real) + len(synthetic) != len(data["v4"]):
        raise ValueError(f"V4 must be 3732 real + 316 synthetic rows, got {len(real)} + {len(synthetic)}")
    if any(r != v3.get(r["call_id"]) for r in real):
        raise ValueError("V4 real rows must equal data_v3/train_fit rows exactly")
    fit, dev, val = {r["call_id"] for r in real}, {r["call_id"] for r in data["dev"]}, {r["call_id"] for r in data["val"]}
    if fit & dev or (fit | dev) != gt.keys() or val != gv.keys():
        raise ValueError("Invalid split IDs against the official gold")
    gold = gt | gv
    acct = lambda ids: {(gold[c].get("series") or {}).get("account_id") or c for c in ids}
    if acct(fit) & acct(dev) or acct(fit | dev) & acct(val):
        raise ValueError("Account/series leakage between splits")
    for key in ("v4", "dev", "val"):
        for row in data[key]:
            if row["weight"] not in (0.3, 1.0) or not isinstance(json.loads(row["target"]), list):
                raise ValueError(f"Invalid SFT row {row['call_id']}")
            call = gold.get(row["call_id"])
            if call is not None and any(line not in row["prompt"] for line in _turn_lines(call)):
                raise ValueError(f"Prompt does not match official gold turns: {row['call_id']}")
            row["target"] = fix_target(row["target"])  # empty object names -> "-" (assembler drops empty names)
    oracle = [assemble(without_gold(gv[r["call_id"]]), r["target"]) for r in data["val"]]
    oracle_metrics = score(data["gold_val"], oracle)
    o = oracle_metrics["official"]
    if o["fact_precision"] != 1.0 or o["fact_recall"] != 1.0:
        raise ValueError(f"Oracle on official gold must have P = R = 1.0: {o}")
    data["gold_dev"] = [gt[r["call_id"]] for r in data["dev"]]
    manifest = {"mode": "official_v2_1",
                "files": {k: {"path": v, "sha256": hashlib.sha256((root / v).read_bytes()).hexdigest(),
                              "rows": len(data[k])} for k, v in PATHS.items()},
                "v4_real_rows": len(real), "v4_synthetic_rows": len(synthetic),
                "oracle": oracle_metrics, "metrics_version": getattr(METRICS, "VERSION", "?"),
                "metrics_sha256": hashlib.sha256((root / "docs/data/case_metrics.py").read_bytes()).hexdigest()}
    return data, manifest
