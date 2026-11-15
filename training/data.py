"""Data checks and official evaluation; usable without ML dependencies."""
import hashlib
import importlib.util
import json
from pathlib import Path

from src.rules.assemble import assemble

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SYSTEM = (
    "Извлеки подтвержденные факты из звонка. Ответь только JSON-массивом. "
    "Ключи факта: t (номер реплики), o (service/device/ticket/client/other), "
    "on (имя объекта), a (service_state/tariff/ticket_status/action/agreement), "
    "v (значение), p (1 или -1), from и to (метки дат). "
    "Метки: now, d-N, d+N, wd-:пн…вс, wd+:пн…вс, w-1, m-1, far. "
    "to=null для незакрытого факта. Не включай неподтвержденные предложения "
    "и отвергнутые догадки. Если фактов нет, ответь []."
)
SPEC = importlib.util.spec_from_file_location("case_metrics", ROOT / "docs/data/case_metrics.py")
METRICS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(METRICS)
if hasattr(METRICS, "load_catalog"):  # v2.1 snaps values to the catalog next to the gold file
    METRICS.load_catalog(str(ROOT / "docs/data/val.jsonl"))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def index(rows):
    result = {r["call_id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate call_id")
    return result


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def score(gold, predictions):
    g, p = index(gold), index(predictions)
    if g.keys() != p.keys():
        raise ValueError("Prediction IDs must match Gold exactly")
    official = METRICS.evaluate(g, p)
    precision, recall = official["fact_precision"], official["fact_recall"]
    correct_dates = 0
    for cid, call in g.items():
        for gf, pf, _ in METRICS.match_facts(call["facts"], p[cid]["facts"]):
            correct_dates += all((gf.get(k) or "")[:10] == (pf.get(k) or "")[:10]
                                 for k in ("valid_from", "valid_to"))
    return {"official": official, "additional": {
        "fact_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
        "dated_fact_recall_all_gold": correct_dates / official["n_gold_facts"]
        if official["n_gold_facts"] else 0,
    }}


def without_gold(call):
    return {k: v for k, v in call.items() if k != "facts"}


def preflight(root=ROOT):
    root = Path(root)
    paths = {"v1": "data_dirty/train_fit.jsonl", "v2": "data_cleaned/train_fit (2).jsonl",
             "dev": "data_dirty/train_dev.jsonl", "dev_v2": "data_cleaned/train_dev (2).jsonl",
             "val": "data_dirty/val.jsonl", "gold_train": "docs/data/train.jsonl",
             "gold_val": "docs/data/val.jsonl"}
    data = {k: read_jsonl(root / v) for k, v in paths.items()}
    for key, expected_rows in {"v1": 3732, "v2": 3732, "dev": 194, "val": 383}.items():
        if len(data[key]) != expected_rows:
            raise ValueError(f"Unexpected {key} size: {len(data[key])}, expected {expected_rows}")
    if (root / paths["dev"]).read_bytes() != (root / paths["dev_v2"]).read_bytes():
        raise ValueError("Dev v1/v2 differ")
    for key in ("v1", "v2", "dev", "val"):
        index(data[key])
        for row in data[key]:
            if row["weight"] not in (0.3, 1.0) or not isinstance(json.loads(row["target"]), list):
                raise ValueError(f"Invalid SFT row {row['call_id']}")
    if [r["call_id"] for r in data["v1"]] != [r["call_id"] for r in data["v2"]]:
        raise ValueError("Fit order/IDs differ")
    pairs = list(zip(data["v1"], data["v2"]))
    if any(a["prompt"] != b["prompt"] for a, b in pairs):
        raise ValueError("Fit prompts differ")
    changed = [a["call_id"] for a, b in pairs if a["target"] != b["target"]]
    weight_changed = sum(a["weight"] != b["weight"] for a, b in pairs)
    if len(changed) != 16 or weight_changed != 11:
        raise ValueError(f"Expected 16 targets / 11 weights changed, got {len(changed)} / {weight_changed}")
    gt, gv = index(data["gold_train"]), index(data["gold_val"])
    fit, dev, val = [set(index(data[k])) for k in ("v1", "dev", "val")]
    if fit & dev or (fit | dev) != gt.keys() or val != gv.keys() or (fit | dev) & val:
        raise ValueError("Invalid split IDs")
    all_gold = gt | gv
    def groups(ids):
        return {(all_gold[c].get("series") or {}).get("account_id") or c for c in ids}
    if groups(fit) & groups(dev) or groups(fit | dev) & groups(val):
        raise ValueError("Account/series leakage")
    for key in ("v1", "v2", "dev", "val"):
        for row in data[key]:
            turns = all_gold[row["call_id"]]["turns"]
            if any(f"[{t['idx']}] {'O' if t['speaker'] == 'operator' else 'C'}: {t['text']}"
                   not in row["prompt"] for t in turns):
                raise ValueError(f"Prompt lost source text: {row['call_id']}")
    oracle = [assemble(without_gold(gv[r["call_id"]]), r["target"]) for r in data["val"]]
    oracle_metrics = score(data["gold_val"], oracle)
    if getattr(METRICS, "VERSION", "1") == "2.1":  # v2.1: object-aware state, recoverable-date temporal
        expected = {"fact_precision": 1.0, "fact_recall": 1.0, "temporal_recall": .861,
                    "state_accuracy": 1.0, "grounding_turn": 1.0}
    else:
        expected = {"fact_precision": 1.0, "fact_recall": 1.0, "temporal_recall": .9003,
                    "state_accuracy": .8925, "grounding_turn": 1.0}
    if any(oracle_metrics["official"][k] != v for k, v in expected.items()):
        raise ValueError(f"Oracle changed: {oracle_metrics}")
    manifest = {"files": {k: {"path": v, "sha256": hashlib.sha256((root/v).read_bytes()).hexdigest(),
                              "rows": len(data[k])} for k, v in paths.items()},
                "changed_target_ids": changed, "changed_weights": weight_changed,
                "oracle": oracle_metrics,
                "metrics_sha256": hashlib.sha256((ROOT/"docs/data/case_metrics.py").read_bytes()).hexdigest()}
    data["gold_dev"] = [gt[r["call_id"]] for r in data["dev"]]
    return data, manifest, oracle


def prefix_ids(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False)


def encode(tokenizer, row):
    prefix = prefix_ids(tokenizer, row["prompt"])
    target = tokenizer.encode(row["target"], add_special_tokens=False) + [tokenizer.eos_token_id]
    return {"call_id": row["call_id"], "input_ids": prefix + target,
            "labels": [-100] * len(prefix) + target, "response_start": len(prefix),
            "weight": row["weight"]}
