"""CPU-only round-trip and official oracle checks; no weights or torch required."""
import json

from fast.data_v3 import fix_target, load_v3
from fast.lines import from_lines, to_lines
from training.data import ROOT, assemble, index, preflight, read_jsonl, score, without_gold


def check():
    data, manifest, _ = preflight()
    load_v3(ROOT, data, manifest)
    gold_train = index(data["gold_train"])
    gold_val = index(data["gold_val"])
    expected = {
        "train_fit": (.8923, .9130, .8695),
        "train_dev": (.8901, .8874, .8626),
        "val": (.9003, .8925, .8688),
    }
    report = {}
    for split, values in expected.items():
        rows = read_jsonl(ROOT / "data_v3" / f"{split}.jsonl")
        gold = gold_val if split == "val" else gold_train
        predictions = []
        for row in rows:
            target = fix_target(row["target"])
            restored, bad = from_lines(to_lines(target))
            if bad or json.loads(target) != json.loads(restored):
                raise AssertionError(f"Fact round-trip failed: {split}/{row['call_id']}")
            call = without_gold(gold[row["call_id"]])
            original, converted = assemble(call, target), assemble(call, restored)
            if json.dumps(original, ensure_ascii=False) != json.dumps(converted, ensure_ascii=False):
                raise AssertionError(f"Assembled bytes differ: {split}/{row['call_id']}")
            predictions.append(converted)
        official = score([gold[row["call_id"]] for row in rows], predictions)["official"]
        wanted = dict(zip(("temporal_recall", "state_accuracy", "grounding_turn"), values))
        wanted.update(fact_precision=1.0, fact_recall=1.0)
        for key, value in wanted.items():
            if official[key] != value:
                raise AssertionError(f"Oracle changed: {split}/{key}={official[key]}, expected {value}")
        report[split] = {"calls": len(rows), "byte_identical": True, "official": official}

    # The experiment evaluates on the original dirty dev/val, not v3 dev/val.
    for key, gold in (("dev", gold_train), ("val", gold_val)):
        for row in data[key]:
            restored, bad = from_lines(to_lines(row["target"]))
            call = without_gold(gold[row["call_id"]])
            if bad or assemble(call, restored) != assemble(call, row["target"]):
                raise AssertionError(f"Evaluation round-trip failed: {key}/{row['call_id']}")
    return report


if __name__ == "__main__":
    print(json.dumps(check(), ensure_ascii=False, indent=2))
