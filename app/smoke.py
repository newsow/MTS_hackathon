"""Run a real local model once and record the result (not a quality benchmark)."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
import time

import psutil

from service.config import Settings
from service.engine import Engine


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path, help="Optional JSON file containing one official call")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    settings = replace(Settings.from_env(), model_path=str(root / "models/base"),
                       adapter_path=str(root / "models/adapter"), offline=True,
                       max_new_tokens=args.max_new_tokens)
    engine = Engine(settings)
    started = time.perf_counter()
    print("Loading the local model...", flush=True)
    engine.load()
    load_seconds = time.perf_counter() - started
    print(f"Loaded in {load_seconds:.2f}s. Generating...", flush=True)
    call = {"call_id": "cpu-smoke:1", "started_at": "2026-11-15T12:00:00",
            "turns": [{"idx": 0, "speaker": "client",
                       "text": "У меня домашний интернет со вчера не работает."}]}
    if args.input:
        call = json.loads(args.input.read_text())
    prediction, meta = engine.predict([call])[0]
    report = {"platform": platform.platform(), "load_seconds": load_seconds,
              "rss_after_inference_bytes": psutil.Process().memory_info().rss,
              "health": engine.health(), "meta": meta, "prediction": prediction,
              "note": "One call, no warmup; not a representative latency benchmark."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
