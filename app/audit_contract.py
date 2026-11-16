"""Check every v3 target through R4 and the date DSL; independent of the model."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import time

from service.vendor.dates import label_to_date
from service.vendor.lines import from_lines, to_lines

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels = Counter()
    rows = facts = converted_dates = 0
    conversion_seconds = 0.0
    split_counts = {}
    for split in ["train_fit", "train_dev", "val"]:
        count = 0
        with (ROOT / f"data_v3/{split}.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                target = json.loads(row["target"])
                started = time.perf_counter()
                encoded = to_lines(row["target"])
                restored, bad = from_lines(encoded)
                conversion_seconds += time.perf_counter() - started
                assert bad == 0 and json.loads(restored) == target, row["call_id"]
                anchor = row["prompt"][6:16] + "T12:00:00+03:00"
                for fact in target:
                    for key in ["from", "to"]:
                        label = fact[key]
                        if label is not None:
                            labels[label] += 1
                            datetime.fromisoformat(label_to_date(label, anchor))
                            converted_dates += 1
                facts += len(target)
                rows += 1
                count += 1
        split_counts[split] = count
    examples = []
    for anchor, label in [("2026-11-13T12:00:00+03:00", "d-1"),
                          ("2026-12-01T12:00:00+03:00", "d-1"),
                          ("2028-03-01T12:00:00+03:00", "d-1"),
                          ("2026-03-31T12:00:00+03:00", "m-1"),
                          ("2026-11-13T12:00:00+03:00", "wd-:пт"),
                          ("2026-11-13T12:00:00+03:00", "far")]:
        examples.append({"started_at": anchor, "model_label": label, "compiled_iso": label_to_date(label, anchor)})
    report = {"rows": rows, "facts": facts, "split_counts": split_counts,
              "roundtrip_equal": True, "converted_dates": converted_dates,
              "json_lines_json_total_seconds": conversion_seconds,
              "json_lines_json_mean_ms_per_call": conversion_seconds / rows * 1000,
              "labels": dict(labels.most_common()), "examples": examples,
              "limitations": ["Tests deterministic compilation, not model selection of the correct label.",
                              "now/d-N preserve anchor time; time of day is not extracted by the learned DSL.",
                              "far is a fixed approximation of 235 days, not an exact historical date.",
                              "Past/future weekday labels are strict: the same weekday means minus/plus seven days."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "labels"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
