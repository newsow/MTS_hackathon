"""Compare assembly/rules/hybrid using saved model answers, without regenerating."""
import argparse
import importlib.util
import json
from pathlib import Path

from service.backend import Generation
from service.engine import postprocess
from service.schemas import Call


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    index = {r["call_id"]: r for r in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate call IDs: {path}")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gold, raw = load(args.gold), load(args.raw)
    if gold.keys() != raw.keys():
        parser.error("Gold and raw prediction IDs must match exactly")
    spec = importlib.util.spec_from_file_location("official_metrics", args.metrics)
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    predictions = {name: {} for name in ["model", "rules", "hybrid"]}
    for cid, record in raw.items():
        call = Call.model_validate(gold[cid]).model_dump(exclude_unset=True)
        if "prediction" in record and record["prediction"]["turns"] != call["turns"]:
            parser.error(f"Saved transcript differs from gold input: {cid}")
        generation = Generation(record["text"], truncated=record.get("hit_token_limit", False))
        predictions["model"][cid] = postprocess(call, generation, hybrid=False)[0]
        predictions["hybrid"][cid] = postprocess(call, generation)[0]
        predictions["rules"][cid] = postprocess(call, Generation("[]"))[0]
    report = {name: metrics.evaluate(gold, rows) for name, rows in predictions.items()}
    report["protocol"] = {"calls": len(gold), "gold": str(args.gold), "raw": str(args.raw),
                          "metrics": str(args.metrics), "regenerated": False,
                          "note": "Replay measures postprocessing only, not CPU model equivalence or latency."}
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in predictions.items():
        (args.output / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values()))
    (args.output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
