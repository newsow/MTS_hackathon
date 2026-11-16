"""JSONL inference, compatible with docs/data/case_metrics.py."""
import argparse
import json
from pathlib import Path
import sys

from .config import Settings
from .engine import Engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must differ")
    engine = Engine(Settings.from_env())
    engine.load()
    # Exclusive creation avoids destroying a previous run.
    with args.input.open() as source, args.output.open("x") as dest:
        count = 0
        for line in source:
            if not line.strip():
                continue
            if args.limit is not None and count >= args.limit:
                break
            result, meta = engine.predict([json.loads(line)])[0]
            dest.write(json.dumps(result, ensure_ascii=False) + "\n")
            dest.flush()
            count += 1
            print(json.dumps({"call": count, **meta}), file=sys.stderr)


if __name__ == "__main__":
    main()
