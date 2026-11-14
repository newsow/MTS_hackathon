"""B0: untrained Qwen3-0.6B with the same prompt, assembler and metrics as the LoRA runs.

Shows what the base model does before any fine-tuning. Reuses training.data and
training.train_lora unchanged, so B0 and LoRA numbers are directly comparable.

Examples (from the repository root):
    python -u scripts/eval_base.py --gpu 0 --split val --limit 50
    python -u scripts/eval_base.py --gpu 0 --split val
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.data import (MODEL, REVISION, ROOT, SYSTEM, preflight, score, without_gold,
                           write_json)


def speed_summary(raw_path):
    records = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    seconds = sorted(r["generation_seconds"] for r in records)
    def pct(q):
        return seconds[min(len(seconds) - 1, int(q * len(seconds)))]
    return {
        "calls": len(records),
        "seconds_mean": statistics.fmean(seconds),
        "seconds_p50": pct(0.5),
        "seconds_p95": pct(0.95),
        "output_tokens_mean": statistics.fmean(r["output_tokens"] for r in records),
        "input_tokens_mean": statistics.fmean(r["input_tokens"] for r in records),
        "parse_errors": sum(r["parse_error"] is not None for r in records),
        "hit_token_limit": sum(bool(r["hit_token_limit"]) for r in records),
        "discarded_facts": sum(r["discarded_facts"] for r in records),
        "calls_per_hour": 3600 / statistics.fmean(seconds) if seconds else None,
    }


def main():
    parser = argparse.ArgumentParser(description="B0: base Qwen3-0.6B without fine-tuning")
    parser.add_argument("--gpu", default="0", help="Physical index or GPU UUID")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--split", choices=["val", "dev"], default="val")
    parser.add_argument("--limit", type=int, help="First N calls only (partial result)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=1024,
                        help="Same default as the LoRA runs")
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--attention", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument("--model", default=MODEL, help="Hub id or local path (tests)")
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    data, manifest, _ = preflight()
    rows = data["val"] if args.split == "val" else data["dev"]
    gold = data["gold_val"] if args.split == "val" else data["gold_dev"]
    if args.limit:
        rows, gold = rows[:args.limit], gold[:args.limit]
    suffix = f"_limit{args.limit}" if args.limit else ""
    out = (args.output or ROOT / "outputs" / f"qwen3_06b_base_{args.split}{suffix}").resolve()
    out.mkdir(parents=True, exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from training.train_lora import predict

    device = torch.device(args.device)
    if args.device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Select exactly one available GPU with --gpu")
        (torch.ones((16, 16), device=device) @ torch.ones((16, 16), device=device)).sum().item()
        torch.cuda.reset_peak_memory_stats()
    set_seed(42)
    dtype = torch.float32 if args.dtype == "float32" else torch.float16

    config = {"baseline": "B0", "model": args.model, "revision": args.revision,
              "system_prompt": SYSTEM, "split": args.split, "limit": args.limit,
              "max_new_tokens": args.max_new_tokens, "dtype": args.dtype,
              "attention": args.attention, "decoding": "greedy", "data_files": manifest["files"]}
    config_path = out / "run_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != config:
            raise ValueError(f"{out} holds a different run; choose another --output")
    else:
        write_json(config_path, config)

    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=dtype,
        attn_implementation=args.attention).to(device)
    load_seconds = time.perf_counter() - started
    calls = {r["call_id"]: without_gold(r) for r in data["gold_train"] + data["gold_val"]}

    predictions = predict(model, tokenizer, rows, calls, out, args.split,
                          args.max_new_tokens, device)
    metrics = score(gold, predictions)
    metrics["partial"] = bool(args.limit)
    write_json(out / f"{args.split}_metrics.json", metrics)
    write_json(out / "speed.json", {
        **speed_summary(out / f"{args.split}_raw_predictions.jsonl"),
        "model_load_seconds": load_seconds,
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
    })
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved to {out}", flush=True)


if __name__ == "__main__":
    main()
