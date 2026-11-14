"""Warm inference latency and throughput for the selected adapter (one GPU)."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def summarize_speed(records, wall_seconds, batch):
    seconds = sum(r["generation_seconds"] for r in records)
    tokens = sum(r["output_tokens"] for r in records)
    durations = sorted(r["generation_seconds"] for r in records)
    return {
        "calls": len(records), "max_batch": batch, "generation_seconds": seconds,
        "wall_seconds": wall_seconds, "output_tokens_including_eos": tokens,
        "calls_per_second_generation": len(records) / seconds,
        "output_tokens_per_second_generation": tokens / seconds,
        "calls_per_second_wall": len(records) / wall_seconds,
        "seconds_per_call_amortized_mean": seconds / len(records),
        "single_call_latency_p50_seconds": durations[len(durations) // 2] if batch == 1 else None,
        "single_call_latency_p95_seconds": durations[min(len(durations) - 1,
                                                       int(.95 * len(durations)))] if batch == 1 else None,
        "output_tokens_mean": tokens / len(records),
        "hit_token_limit": sum(r["hit_token_limit"] for r in records),
        "parse_errors": sum(r["parse_error"] is not None for r in records),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--calls", type=int, default=64)
    p.add_argument("--gpu", default="0")
    args = p.parse_args()
    if args.calls < 1:
        p.error("--calls must be positive")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch
    from transformers import AutoTokenizer, set_seed
    from types import SimpleNamespace
    from fast.data import prefix_ids, system_for
    from fast.generate import generate
    from fast.train import load_model
    from training.data import read_jsonl, without_gold, write_json

    config = json.loads((args.run / "run_config.json").read_text(encoding="utf-8"))
    config["eval_only"] = str(args.run / "model_best")
    config["base_only"] = False
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    set_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(args.run / "tokenizer")
    model = load_model(SimpleNamespace(**config), device, False)
    all_rows = read_jsonl(ROOT / "data_dirty/val.jsonl")
    system = system_for(config["format"])
    # Cover the full prompt-length range, including the longest call.
    ordered = sorted(all_rows, key=lambda r: len(prefix_ids(tokenizer, r["prompt"], system)))
    count = min(args.calls, len(ordered))
    rows = [ordered[round(i * (len(ordered) - 1) / max(1, count - 1))] for i in range(count)]
    calls = {r["call_id"]: without_gold(r) for r in read_jsonl(ROOT / "docs/data/val.jsonl")}
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "gpu": torch.cuda.get_device_name(), "gpu_count_used": 1,
        "adapter": str(args.run / "model_best"), "format": config["format"],
        "precision": config["gen_precision"], "call_ids": [r["call_id"] for r in rows],
        "selection": "64 by default, evenly spaced over val sorted by prompt token length",
        "timing": "CUDA synchronized; generation excludes model load, tokenization, decode and assemble; wall includes tokenization/decode/assemble/journal",
        "warmup_calls_per_mode": min(2, len(rows)),
        "note": "Warm-cache measurements; batch time/call is throughput, not individual request latency. Same calls in both modes; all 383 val calls are scored separately during training.",
    }
    for label, batch in (("single", 1), ("batch", config["gen_batch"])):
        options = dict(device=device, max_new_tokens=config["max_new_tokens"], max_batch=batch,
                       token_budget=config["gen_token_budget"], fp16=config["gen_precision"] == "fp16",
                       fmt=config["format"])
        with tempfile.TemporaryDirectory() as warmup:
            generate(model, tokenizer, rows[-2:], calls, warmup, "warmup", **options)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        _, records = generate(model, tokenizer, rows, calls, args.output / label, label, **options)
        torch.cuda.synchronize()
        report[label] = summarize_speed(records, time.perf_counter() - started, batch)
        report[label]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        write_json(args.output / "inference_speed.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
