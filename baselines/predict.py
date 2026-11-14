from __future__ import annotations
import argparse
import statistics
import threading
import time
from pathlib import Path
from .common import fresh_dir, load_json, provenance, read_jsonl, save_json, sha256, write_jsonl
from .inference import predict_call
from .modeling import load_model


class MemorySampler:
    def __enter__(self):
        import psutil
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        def sample():
            while not self.stop.wait(0.05):
                self.peak = max(self.peak, self.process.memory_info().rss)
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop.set()
        self.thread.join()


def run_prediction(config, input_path, output, checkpoint=None, device="auto", limit=None):
    import torch
    if config["method"] != "none" and checkpoint is None:
        raise ValueError("B1/B2 require --model pointing to a trained final/checkpoint directory")
    calls = read_jsonl(input_path)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        calls = calls[:limit]
    if not calls:
        raise ValueError("Input has no calls")
    out = fresh_dir(output)
    save_json(out / "status.json", {"status": "running", "expected_calls": len(calls)})
    with MemorySampler() as memory:
        start = time.perf_counter()
        model, tokenizer, meta = load_model(config, checkpoint, device)
        load_seconds = time.perf_counter() - start
        if meta["device"] == "cuda":
            torch.cuda.reset_peak_memory_stats()
        warmup = min(max(0, config.get("warmup_calls", 3)), len(calls))
        for c in calls[:warmup]:
            predict_call(model, tokenizer, c, config)
        predictions, diagnostics = [], []
        start = time.perf_counter()
        for i, c in enumerate(calls):
            pred, diag = predict_call(model, tokenizer, c, config)
            predictions.append(pred)
            diagnostics.append(diag)
            if (i + 1) % 25 == 0:
                print(f"Predicted {i+1}/{len(calls)}", flush=True)
        total = time.perf_counter() - start
    times = sorted(d["seconds"] for d in diagnostics)
    # Linear interpolation: explicit and stable even for small subsets.
    def percentile(p):
        index = (len(times) - 1) * p
        lo, hi = int(index), min(int(index) + 1, len(times) - 1)
        return times[lo] + (times[hi] - times[lo]) * (index - lo)
    speed = {"calls": len(calls), "partial": limit is not None, "batch_size": 1,
        "load_seconds": load_seconds, "warmup_calls_excluded": warmup, "inference_seconds": total,
        "latency_mean_seconds": statistics.mean(times), "latency_p50_seconds": percentile(.5),
        "latency_p95_seconds": percentile(.95), "calls_per_hour": len(calls) / total * 3600,
        "generated_tokens_per_second_end_to_end": sum(d["generated_tokens"] for d in diagnostics) / total,
        "transcript_seconds_per_wall_second": sum(c.get("duration_sec", 0) for c in calls) / total,
        "process_peak_rss_bytes_sampled": memory.peak,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if meta["device"] == "cuda" else None,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if meta["device"] == "cuda" else None,
        "windows": sum(len(d["windows"]) for d in diagnostics),
        "calls_with_parser_issues": sum(any(w["issues"] for w in d["windows"]) for d in diagnostics),
        "windows_hitting_token_limit": sum(w["hit_token_limit"] for d in diagnostics for w in d["windows"]),
        "model": meta}
    write_jsonl(out / "predictions.jsonl", predictions)
    write_jsonl(out / "generations.jsonl", diagnostics)
    save_json(out / "speed.json", speed)
    save_json(out / "run.json", {"config": config, "input_sha256": sha256(input_path),
                                "input": str(input_path), "environment": provenance(), "model": meta})
    save_json(out / "status.json", {"status": "complete", "calls": len(calls)})
    return speed


def main():
    p = argparse.ArgumentParser(description="Generate B0/B1/B2 predictions without using gold facts")
    p.add_argument("--config", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--limit", type=int)
    p.add_argument("--prompt-mode", choices=["sft", "fewshot"], help="For controlled prompt ablations")
    a = p.parse_args()
    config = load_json(a.config)
    if a.prompt_mode:
        config["prompt_mode"] = a.prompt_mode
    if a.model and Path(a.model, "baseline_config.json").exists():
        trained = load_json(Path(a.model, "baseline_config.json"))
        if trained["method"] != config["method"]:
            raise ValueError("Model training method and inference config do not match")
    result = run_prediction(config, a.input, a.output, a.model, a.device, a.limit)
    print(f"{result['calls']} calls; p50={result['latency_p50_seconds']:.3f}s; see {a.output}")


if __name__ == "__main__":
    main()
