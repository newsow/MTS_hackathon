"""Official v2.1 mode: train on data_v4, select and evaluate against the OFFICIAL package gold.

Gold:     docs/data/official_v2_1/{train,val}.jsonl  (organizers' package v2.1, checksums in CHECKSUMS.txt;
          re-grounded turns, id-like object names emptied, phones masked — the same fixes as data_v3)
Train:    data_v4/train_fit.jsonl  (4 048 rows = the 3 732 data_v3 rows unchanged + 316 state-synthetic rows)
Dev/val:  data_v3/train_dev.jsonl, data_v3/val.jsonl  (prompts match the official gold turns exactly)

V5 (version="v5"): data_v5/train_fit.jsonl, any size and composition. Checked instead of fixed counts:
no dev/val call ids, no account overlap with dev/val, real rows match the official gold turns, synthetic
rows do not reuse dev/val transcript lines; the composition against V4 goes into the manifest.

Returns the same (data, manifest) shape as training.data.preflight, so fast.train can use either path.
"""
import re
import hashlib
import json

from fast.data_v3 import fix_target
from src.rules.assemble import assemble
from training.data import METRICS, index, read_jsonl, score, without_gold

V5_PATH = "data_v5/train_fit.jsonl"
PATHS = {"v4": "data_v4/train_fit.jsonl", "v3_fit": "data_v3/train_fit.jsonl",
         "dev": "data_v3/train_dev.jsonl", "val": "data_v3/val.jsonl",
         "gold_train": "docs/data/official_v2_1/train.jsonl", "gold_val": "docs/data/official_v2_1/val.jsonl"}
EXPECTED_ROWS = {"v4": 4048, "v3_fit": 3732, "dev": 194, "val": 383, "gold_train": 3926, "gold_val": 383}


def _turn_lines(call):
    return [f"[{t['idx']}] {'O' if t['speaker'] == 'operator' else 'C'}: {t['text']}" for t in call["turns"]]


def _v5_composition(rows, v4, gt, gv, dev_ids, val_ids, gold):
    """Check V5 for leakage and describe it against V4. Raises on any dev/val leakage."""
    ids = [r["call_id"] for r in rows]
    if dev_ids & set(ids) or val_ids & set(ids):
        raise ValueError(f"V5 contains dev/val calls: {sorted((dev_ids | val_ids) & set(ids))[:5]}")
    acct = lambda c: (gold[c].get("series") or {}).get("account_id") or c
    held = {acct(c) for c in dev_ids | val_ids}
    real = [r for r in rows if r["call_id"] in gt]
    leaked = sorted({r["call_id"] for r in real if acct(r["call_id"]) in held})
    if leaked:
        raise ValueError(f"V5 real rows share accounts with dev/val: {leaked[:5]}")
    long_lines = {t["text"].strip() for c in dev_ids | val_ids for t in gold[c]["turns"] if len(t["text"].strip()) >= 40}
    line_re = re.compile(r"^\[\d+\] [OC]: (.*)$", re.M)
    for r in rows:
        if r["call_id"] in gt:
            continue
        reused = long_lines & {m.strip() for m in line_re.findall(r["prompt"])}
        if len(reused) >= 3:
            raise ValueError(f"V5 synthetic row {r['call_id']} reuses {len(reused)} dev/val transcript lines")
    v4i = index(v4)
    same = sum(1 for r in rows if v4i.get(r["call_id"]) == r)
    changed = sum(1 for r in rows if r["call_id"] in v4i and v4i[r["call_id"]] != r)
    return {"rows": len(rows), "real_rows": len(real), "synthetic_rows": len(rows) - len(real),
            "identical_to_v4": same, "same_call_changed_vs_v4": changed,
            "new_vs_v4": sum(1 for r in rows if r["call_id"] not in v4i),
            "v4_rows_dropped": sum(1 for c in v4i if c not in set(ids))}


def load_official(root, version="v4"):
    paths = dict(PATHS, v5=V5_PATH) if version == "v5" else PATHS
    if version == "v5" and not (root / V5_PATH).exists():
        raise FileNotFoundError(f"{V5_PATH} not found: put the V5 training file there")
    data = {k: read_jsonl(root / v) for k, v in paths.items()}
    for key, n in EXPECTED_ROWS.items():
        if len(data[key]) != n:
            raise ValueError(f"Unexpected {key} size: {len(data[key])}, expected {n}")
    for key in ("v4", "dev", "val", "gold_train", "gold_val") + (("v5",) if version == "v5" else ()):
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
    v5_info = None
    if version == "v5":
        v5_info = _v5_composition(data["v5"], data["v4"], gt, gv, dev, val, gold)
    for key in ("v4", "dev", "val") + (("v5",) if version == "v5" else ()):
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
                              "rows": len(data[k])} for k, v in paths.items()},
                "train_version": version, "v5_composition": v5_info,
                "v4_real_rows": len(real), "v4_synthetic_rows": len(synthetic),
                "oracle": oracle_metrics, "metrics_version": getattr(METRICS, "VERSION", "?"),
                "metrics_sha256": hashlib.sha256((root / "docs/data/case_metrics.py").read_bytes()).hexdigest()}
    return data, manifest
