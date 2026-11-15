"""Fast single-GPU training on Emil's SFT data: LoRA or full fine-tuning.

Same data checks, prompt, target format, weighted response-only loss, assembler and
official metrics as training/train_lora.py. What changes is only how fast it runs:
  * fp16 mixed precision with a gradient scaler (--precision fp16)
  * no gradient checkpointing by default (--checkpointing turns it back on)
  * micro-batches packed by a token budget, left padded (--microbatch-tokens, at most
    --microbatch calls); every optimizer step still sees the same 16 calls in the same
    order, with the same per-call loss
  * a step that runs out of GPU memory is redone call by call with checkpointing
    instead of crashing the run (counted as oom_fallback_steps)
  * batched fp16 generation for dev/val (--gen-batch, --gen-precision)
  * fewer dev evaluations (--evals-per-epoch) and an optional dev subset (--dev-limit)
  * broken JSON answers keep their complete facts (--no-salvage switches it off)
Modes without training: --base-only (B0, untrained model) and --eval-only (saved model).

Example: python -m fast.train --data v2 --gpu 1 --output /srv/mlteam/artifacts/R3_lora_v2_fast
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast.data import encode, system_for
from training.data import (MODEL, REVISION, ROOT, index, preflight, score,
                           without_gold, write_json, write_jsonl)

KEY_METRICS = ("fact_precision", "fact_recall", "temporal_recall", "state_accuracy",
               "grounding_turn")


def metric_line(label, metrics):
    """One readable line with the numbers that matter, for the log."""
    o, a = metrics["official"], metrics["additional"]
    def fmt(v):
        return "None" if v is None else f"{v:.4f}"
    parts = [f"{k}={fmt(o[k])}" for k in KEY_METRICS]
    parts += [f"F1={fmt(a['fact_f1'])}", f"dated_all={fmt(a['dated_fact_recall_all_gold'])}",
              f"pred_facts={o['n_pred_facts']}/{o['n_gold_facts']}"]
    return f"[METRICS] {label}: " + "  ".join(parts)


def collate(examples, pad_id, device):
    """Left-pad a micro-batch so every response ends at the last position."""
    import torch
    width = max(len(e["input_ids"]) for e in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(examples), width), dtype=torch.long)
    for i, e in enumerate(examples):
        n = len(e["input_ids"])
        ids[i, width - n:] = torch.tensor(e["input_ids"], dtype=torch.long)
        mask[i, width - n:] = 1
    positions = (mask.cumsum(dim=1) - 1).clamp(min=0)
    responses = [len(e["input_ids"]) - e["response_start"] for e in examples]
    return ids.to(device), mask.to(device), positions.to(device), responses


def microbatch_loss(model, examples, window_size, pad_id, device, autocast):
    """Sum of weight * mean response CE / window_size, exactly Emil's per-call contribution."""
    import torch
    ids, mask, positions, responses = collate(examples, pad_id, device)
    tail = max(responses) + 1
    with torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
        logits = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                       use_cache=False, logits_to_keep=tail).logits
    total, losses = 0.0, []
    for i, (e, r) in enumerate(zip(examples, responses)):
        # logits[i, j] predicts token at absolute position width - tail + j + 1
        pred = logits[i, tail - r - 1:tail - 1].float()
        target = ids[i, ids.shape[1] - r:]
        loss = torch.nn.functional.cross_entropy(pred, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss on {e['call_id']} (forward overflow?)")
        losses.append(loss.detach())
        total = total + loss * e["weight"] / window_size
    return total, losses


def split_window(window, examples, microbatch, token_budget=None):
    """Sort a step's calls by length (longest first) and cut into micro-batches of at most
    `microbatch` calls and, if given, at most `token_budget` padded tokens (calls * longest).
    A call longer than the budget goes alone. The step's set of calls is unchanged."""
    ordered = sorted(window, key=lambda i: len(examples[i]["input_ids"]), reverse=True)
    chunks, current = [], []
    for i in ordered:
        longest = len(examples[current[0]]["input_ids"]) if current else 0
        if current and (len(current) >= microbatch or
                        (token_budget and (len(current) + 1) * longest > token_budget)):
            chunks.append(current)
            current = []
        current.append(i)
    if current:
        chunks.append(current)
    return chunks


def _accumulate(model, chunks, examples, window_size, pad_id, device, fp16, scaler):
    step_loss = 0.0
    for chunk in chunks:
        loss, _ = microbatch_loss(model, [examples[i] for i in chunk], window_size, pad_id, device, fp16)
        scaler.scale(loss).backward()
        step_loss += loss.detach().item()
    return step_loss


def backward_window(model, optimizer, window, examples, args, pad_id, device, fp16, scaler):
    """Accumulate the gradients of one optimizer step. Returns (weighted loss, fell_back).

    On CUDA out of memory the partial gradients are dropped and the whole step is redone
    one call at a time with gradient checkpointing, so the result is the same step."""
    import torch
    chunks = split_window(window, examples, args.microbatch, args.microbatch_tokens)
    try:
        return _accumulate(model, chunks, examples, len(window), pad_id, device, fp16, scaler), False
    except torch.cuda.OutOfMemoryError:
        pass  # retry outside the except block so the failed graph can be freed
    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    singles = [[i] for c in chunks for i in c]
    toggle = not args.checkpointing
    if toggle:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        return _accumulate(model, singles, examples, len(window), pad_id, device, fp16, scaler), True
    finally:
        if toggle:
            model.gradient_checkpointing_disable()


def evaluate(model, tokenizer, rows, gold, calls, folder, name, args, device):
    from fast.generate import generate, summarize
    predictions, records = generate(
        model, tokenizer, rows, calls, folder, name, device=device,
        max_new_tokens=args.max_new_tokens, max_batch=args.gen_batch,
        token_budget=args.gen_token_budget, fp16=args.gen_precision == "fp16",
        salvage_json=not args.no_salvage, min_new_tokens=args.gen_min_new_tokens, fmt=args.format)
    metrics = score(gold, predictions)
    metrics["generation"] = summarize(records)
    write_json(Path(folder) / f"{name}_metrics.json", metrics)
    return metrics


def quality_of(metrics):
    o = metrics["official"]
    if not o["n_pred_facts"]:
        return -1.0  # never select a checkpoint that outputs no facts
    return (o["temporal_recall"] or 0) + (o["state_accuracy"] or 0)


def train(model, tokenizer, examples, dev_rows, gold_dev, calls, args, out, device, pad_id):
    import torch
    from tqdm import tqdm
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01, foreach=False)
    per_epoch = math.ceil(len(examples) / args.effective_batch)
    if args.steps:  # fixed optimizer budget, as in the night baselines (N01/N06: 300 steps, warmup 15)
        total_steps = sched_steps = args.steps
        n_epochs = math.ceil(args.steps / per_epoch)
        warmup = args.warmup_steps if args.warmup_steps is not None else max(1, math.ceil(.05 * args.steps))
    else:
        total_steps = per_epoch * args.epochs if args.max_steps is None else args.max_steps
        sched_steps, n_epochs = per_epoch * args.epochs, args.epochs
        warmup = max(1, math.ceil(.05 * sched_steps))
    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return .5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, sched_steps - warmup))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    fp16 = args.precision == "fp16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    eval_points = {math.ceil(per_epoch * k / args.evals_per_epoch) for k in range(1, args.evals_per_epoch + 1)}
    global_step, best, skipped, late_skipped, fallbacks = 0, -math.inf, 0, 0, 0
    bar = tqdm(total=min(len(examples) * n_epochs, total_steps * args.effective_batch),
               desc="training", unit="call", dynamic_ncols=True, mininterval=1)
    started = time.perf_counter()
    for epoch in range(n_epochs):
        order = list(range(len(examples)))
        random.Random(args.seed + epoch).shuffle(order)  # identical to Emil's order
        for offset in range(0, len(order), args.effective_batch):
            if global_step >= total_steps:
                break
            window = order[offset:offset + args.effective_batch]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            step_loss, fell_back = backward_window(model, optimizer, window, examples, args,
                                                   pad_id, device, fp16, scaler)
            fallbacks += fell_back
            bar.update(len(window))
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            finite = bool(torch.isfinite(grad_norm))
            if not finite and not fp16:
                raise FloatingPointError(f"Nonfinite gradient norm at step {global_step + 1}")
            skipped += not finite
            scaler.step(optimizer)  # skips the update when gradients overflowed
            scaler.update()
            scheduler.step()
            global_step += 1
            # The first steps of fp16 always skip a few updates while GradScaler searches for its scale
            # (it starts at 65536 and halves on every overflow), so only overflows after step 20 count.
            if global_step > 20:
                late_skipped += not finite
                if late_skipped >= 5 and late_skipped > 0.02 * (global_step - 20):
                    raise FloatingPointError(f"{late_skipped} of {global_step - 20} steps after step 20 overflowed "
                                             f"in fp16; use --precision fp32")
            log = {"step": global_step, "epoch": epoch + (offset + len(window)) / len(order),
                   "weighted_loss": step_loss, "grad_norm": float(grad_norm) if finite else None,
                   "lr": scheduler.get_last_lr()[0], "skipped_steps": skipped, "late_skipped_steps": late_skipped,
                   "oom_fallback_steps": fallbacks,
                   "seconds": time.perf_counter() - started,
                   "batch_ids": [examples[i]["call_id"] for i in window],
                   "tokens": sum(len(examples[i]["input_ids"]) for i in window),
                   "answer_tokens": sum(len(examples[i]["input_ids"]) - examples[i]["response_start"] for i in window)}
            if device.type == "cuda":
                log["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            with (out / "training_log.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(log) + "\n")
            bar.set_postfix(step=f"{global_step}/{total_steps}", epoch=f"{log['epoch']:.2f}",
                            loss=f"{step_loss:.4f}", lr=f"{log['lr']:.2e}",
                            gnorm="inf" if not finite else f"{float(grad_norm):.2f}",
                            skipped=skipped, oom=fallbacks, refresh=False)
            if global_step == 1 or global_step % 10 == 0:
                tqdm.write(json.dumps(log))
            epoch_step = offset // args.effective_batch + 1
            due = global_step in args.eval_steps if args.eval_steps else epoch_step in eval_points
            if due and not args.no_dev_eval:
                folder = out / f"dev_step_{global_step:06d}"
                metrics = evaluate(model, tokenizer, dev_rows, gold_dev, calls, folder, "dev", args, device)
                tqdm.write(metric_line(f"dev step {global_step} (epoch {log['epoch']:.2f})", metrics))
                if args.save_eval_checkpoints:
                    model.save_pretrained(folder / "model", safe_serialization=True)
                quality = quality_of(metrics)
                if quality > best:
                    best = quality
                    model.save_pretrained(out / "model_best", safe_serialization=True)
                    write_json(out / "checkpoint_selection.json", {
                        "step": global_step, "score": quality, "metrics": metrics,
                        "rule": "max temporal_recall + state_accuracy on dev; no-fact checkpoints excluded; earliest tie"})
                    tqdm.write(f"[BEST] step {global_step}: temporal+state={quality:.4f}")
    bar.close()
    model.save_pretrained(out / "model_last", safe_serialization=True)
    if not (out / "model_best").exists():  # no dev evaluation happened
        model.save_pretrained(out / "model_best", safe_serialization=True)
    return {"steps": global_step, "skipped_steps": skipped, "late_skipped_steps": late_skipped,
                   "oom_fallback_steps": fallbacks,
            "seconds": time.perf_counter() - started}


def load_model(args, device, trainable):
    import torch
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, PeftModel, get_peft_model
    source = args.model_path or args.model
    revision = None if args.model_path else args.revision
    if args.init_model and not args.eval_only:  # continue full fine-tuning from saved full weights
        source, revision = args.init_model, None
    fp16_base = args.precision == "fp16" and device.type == "cuda"
    if args.method == "lora":
        # Frozen base can live in fp16; the adapter stays fp32 (PEFT autocast_adapter_dtype).
        dtype = torch.float16 if fp16_base else torch.float32
    else:
        dtype = torch.float32  # full fine-tuning keeps fp32 master weights, fp16 only in autocast
    if args.eval_only and args.method == "full":
        base = AutoModelForCausalLM.from_pretrained(args.eval_only, torch_dtype=dtype,
                                                    attn_implementation=args.attention)
        return base.to(device)
    base = AutoModelForCausalLM.from_pretrained(source, revision=revision, torch_dtype=dtype,
                                                attn_implementation=args.attention,
                                                use_safetensors=True)
    if args.base_only:
        return base.to(device)
    if args.eval_only:
        return PeftModel.from_pretrained(base, args.eval_only).to(device)
    if args.method == "lora" and args.init_adapter:
        model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)
    elif args.method == "lora":
        model = get_peft_model(base, LoraConfig(
            task_type="CAUSAL_LM", r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    else:
        model = base
    model.to(device)
    if args.checkpointing and trainable:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    return model


def main(argv=None):
    p = argparse.ArgumentParser(description="Fast LoRA / full fine-tuning on Emil's SFT data")
    p.add_argument("--data", choices=["v1", "v2", "v3", "v4", "v5"], default="v2",
                   help="v3 = data_v3/train_fit.jsonl; v4 = data_v4, v5 = data_v5/train_fit.jsonl; both with OFFICIAL v2.1 gold (fast/data_official.py)")
    p.add_argument("--method", choices=["lora", "full"], default="lora")
    p.add_argument("--format", choices=["json", "lines"], default="json")
    p.add_argument("--init-adapter", help="LoRA only: continue training this saved adapter")
    p.add_argument("--init-model", help="Full only: continue training these saved full weights "
                                        "(e.g. model_best of a finished --method full run)")
    p.add_argument("--steps", type=int, help="Fixed optimizer-step budget; cosine schedule ends at it")
    p.add_argument("--warmup-steps", type=int, help="Warmup steps with --steps (default 5%%)")
    p.add_argument("--eval-steps", type=lambda s: {int(x) for x in s.split(",") if x},
                   help="Dev evaluation at these global steps, e.g. 150,300 (replaces --evals-per-epoch)")
    p.add_argument("--save-eval-checkpoints", action="store_true", help="Also save the model at every dev evaluation")
    p.add_argument("--gpu", default="0", help="Physical index or UUID, set before importing torch")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--effective-batch", type=int, default=16)
    p.add_argument("--lr", type=float, help="Default 1e-4 for LoRA, 2e-5 for full")
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--lora-dropout", type=float, default=.05)
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp16")
    p.add_argument("--checkpointing", action="store_true", help="Recompute activations to save memory")
    p.add_argument("--microbatch", type=int, default=16, help="Max calls per micro-batch")
    p.add_argument("--microbatch-tokens", type=int, default=10000,
                   help="Max padded tokens (calls * longest) per micro-batch; 0 = no limit")
    p.add_argument("--evals-per-epoch", type=int, default=1)
    p.add_argument("--dev-limit", type=int, help="Evaluate on the first N dev calls only")
    p.add_argument("--no-dev-eval", action="store_true")
    p.add_argument("--gen-batch", type=int, default=16)
    p.add_argument("--gen-token-budget", type=int, default=40000,
                   help="Max batch * longest prompt, in tokens, per generation batch")
    p.add_argument("--gen-precision", choices=["fp32", "fp16"], default="fp16")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--gen-min-new-tokens", type=int, default=0,
                   help="Speed tests only: force answers this long (a barely trained model answers '[]')")
    p.add_argument("--max-seq-length", type=int, default=16384)
    p.add_argument("--attention", choices=["sdpa", "eager"], default="sdpa")
    p.add_argument("--no-salvage", action="store_true", help="Emil's behaviour: broken JSON gives no facts")
    p.add_argument("--max-steps", type=int, help="Stop after N optimizer steps (benchmarks)")
    p.add_argument("--train-limit", type=int, help="Use the first N training calls (smoke)")
    p.add_argument("--val-limit", type=int, help="Final evaluation on the first N val calls")
    p.add_argument("--base-only", action="store_true", help="B0: no training, evaluate the base model")
    p.add_argument("--eval-only", help="Path to a saved adapter (LoRA) or model (full); no training")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--model-path", help="Local model directory instead of the hub id (tests)")
    args = p.parse_args(argv)
    if args.base_only and args.format == "lines":
        p.error("B0 uses JSON; the untrained model has not learned the lines format")
    if args.init_adapter and args.method != "lora":
        p.error("--init-adapter needs --method lora")
    if args.init_model and args.method != "full":
        p.error("--init-model needs --method full")
    if args.init_model and not (Path(args.init_model) / "model.safetensors").exists() and             not list(Path(args.init_model).glob("model-*.safetensors")):
        p.error(f"--init-model: no model.safetensors in {args.init_model}")
    if args.lr is None:
        args.lr = 1e-4 if args.method == "lora" else 2e-5
    if min(args.epochs, args.effective_batch, args.microbatch, args.evals_per_epoch,
           args.gen_batch, args.max_new_tokens) < 1:
        p.error("Sizes must be positive")

    if args.data in ("v4", "v5"):
        from fast.data_official import load_official
        data, manifest = load_official(ROOT, args.data)
        if manifest.get("v5_composition"):
            print(f"V5 composition: {manifest['v5_composition']}", flush=True)
    else:
        data, manifest, _ = preflight()
    if args.data == "v3":
        from fast.data_v3 import load_v3
        load_v3(ROOT, data, manifest)
    if args.format == "lines":
        from fast.lines import to_lines
        for row in data[args.data]:
            row["target"] = to_lines(row["target"])
    system = system_for(args.format)
    print(f"Data checks passed; oracle: {manifest['oracle']['official']}", flush=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # varied batch shapes
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from tqdm import tqdm
    from transformers import AutoTokenizer, set_seed

    device = torch.device(args.device)
    if args.device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Select exactly one available GPU with --gpu")
        (torch.ones((16, 16), device=device) @ torch.ones((16, 16), device=device)).sum().item()
        torch.cuda.reset_peak_memory_stats()
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    set_seed(args.seed)

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=bool(args.eval_only or args.base_only))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path or args.model,
                                              revision=None if args.model_path else args.revision)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    rows, dev, val = data[args.data], data["dev"], data["val"]
    gold_dev, gold_val = data["gold_dev"], data["gold_val"]
    if args.train_limit:
        rows = rows[:args.train_limit]
    if args.dev_limit:
        dev, gold_dev = dev[:args.dev_limit], gold_dev[:args.dev_limit]
    if args.val_limit:
        val, gold_val = val[:args.val_limit], gold_val[:args.val_limit]
    calls = {r["call_id"]: without_gold(r) for r in data["gold_train"] + data["gold_val"]}
    training = not (args.base_only or args.eval_only)

    config = {k: (str(v) if isinstance(v, Path) else sorted(v) if isinstance(v, set) else v)
              for k, v in vars(args).items()}
    config.update(_provenance(device))
    config.update({"system_prompt": system, "data_files": manifest["files"],
                   "packages": {d: importlib.metadata.version(d) for d in
                                ("torch", "transformers", "peft") if _has(d)}})
    write_json(out / "run_config.json", config)

    examples = []
    if training:
        examples = [encode(tokenizer, r, system) for r in tqdm(rows, desc="tokenize train", unit="call",
                                                                 dynamic_ncols=True, mininterval=1)]
        if examples:
            sample = tokenizer.decode(examples[0]["input_ids"], skip_special_tokens=False)
            print("Encoded training example (including EOS):\n" + sample, flush=True)
            (out / "encoded_example.txt").write_text(sample, encoding="utf-8")
        too_long = [e["call_id"] for e in examples if len(e["input_ids"]) > args.max_seq_length]
        if too_long:
            raise ValueError(f"No truncation allowed; raise --max-seq-length. IDs: {too_long[:10]}")
        write_json(out / "data_manifest.json", manifest)

    model = load_model(args, device, training)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    write_json(out / "parameters.json", {"total": n_params, "trainable": n_train})
    print(f"Parameters: total={n_params:,} trainable={n_train:,} method={args.method} "
          f"precision={args.precision} microbatch={args.microbatch} microbatch_tokens={args.microbatch_tokens} "
          f"checkpointing={args.checkpointing}",
          flush=True)

    resources = {}
    if training:
        resources = train(model, tokenizer, examples, dev, gold_dev, calls, args, out, device, pad_id)
        if device.type == "cuda":
            resources["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            resources["gpu"] = torch.cuda.get_device_name()
        resources["calls_trained"] = min(len(examples) * args.epochs,
                                         resources["steps"] * args.effective_batch)
        resources["seconds_per_call"] = resources["seconds"] / max(1, resources["calls_trained"])
        write_json(out / "training_resources.json", resources)
        print(f"Training done: {json.dumps(resources)}", flush=True)
        if args.max_steps is not None and args.val_limit is None:
            print("Benchmark run (--max-steps): skipping full val; pass --val-limit to time generation",
                  flush=True)
            return
        # Final evaluation from the selected checkpoint, as in Emil's pipeline.
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        args.eval_only = str(out / "model_best")
        model = load_model(args, device, False)

    val_metrics = evaluate(model, tokenizer, val, gold_val, calls, out, "val", args, device)
    val_metrics["partial"] = bool(args.val_limit)
    write_json(out / "val_metrics.json", val_metrics)
    if device.type == "cuda":
        resources["peak_allocated_bytes_total"] = torch.cuda.max_memory_allocated()
    print(metric_line("VAL", val_metrics), flush=True)
    print(f"Generation: {json.dumps(val_metrics['generation'], ensure_ascii=False)}", flush=True)
    print(f"Saved to {out}", flush=True)


def _provenance(device):
    """Where and from which code this run came: git commit, dirty flag, host, GPU."""
    import platform
    import subprocess
    info = {"host": platform.node(), "python": platform.python_version(), "device": str(device)}
    try:
        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                            text=True, timeout=20).stdout.strip()
        info["git_branch"] = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT,
                                            capture_output=True, text=True, timeout=20).stdout.strip()
        info["git_dirty"] = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                                capture_output=True, text=True, timeout=20).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        info["git_commit"] = None
    try:
        import torch
        if device.type == "cuda":
            info["gpu"] = torch.cuda.get_device_name()
    except Exception:  # noqa: BLE001 - provenance must never stop a run
        pass
    return info


def _has(dist):
    try:
        importlib.metadata.version(dist)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


if __name__ == "__main__":
    main()
