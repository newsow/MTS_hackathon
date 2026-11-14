"""Single-GPU FP32 LoRA, with explicit example-weighted response-only loss."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import time

from training.data import (ROOT, MODEL, REVISION, SYSTEM, assemble, encode, index,
                           prefix_ids, preflight, read_jsonl, score, without_gold,
                           write_json, write_jsonl)


def response_loss(model, example, device):
    import torch
    ids = torch.tensor([example["input_ids"]], dtype=torch.long, device=device)
    start = example["response_start"]
    # Qwen3 computes vocab logits only for the tail, saving memory on long inputs.
    # The extra position predicts the first response token; the final logit is unused.
    result = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                   logits_to_keep=ids.shape[1] - start + 1)
    return torch.nn.functional.cross_entropy(
        result.logits[0, :-1].float(), ids[0, start:])


def adapter_hash(model):
    import torch
    from peft import get_peft_model_state_dict
    digest = hashlib.sha256()
    for key, value in sorted(get_peft_model_state_dict(model).items()):
        digest.update(key.encode())
        digest.update(value.detach().to(dtype=torch.float32, device="cpu").numpy().tobytes())
    return digest.hexdigest()


def predict(model, tokenizer, rows, calls, output, name, max_new_tokens, device):
    """Journal each prediction; resume inference from a complete JSONL prefix."""
    import torch
    output = Path(output)
    raw_path = output / f"{name}_raw_predictions.jsonl"
    expected = [row["call_id"] for row in rows]
    records = []
    if raw_path.exists():
        lines = raw_path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                if i != len(lines) - 1:
                    raise
                # A crash may leave one partial final line; regenerate that call.
        if [r["call_id"] for r in records] != expected[:len(records)]:
            raise ValueError(f"Unexpected IDs in {raw_path}")
        write_jsonl(raw_path, records)
    from tqdm import tqdm
    model.eval()
    model.config.use_cache = True
    parse_errors = sum(r["parse_error"] is not None for r in records)
    limit_hits = sum(bool(r["hit_token_limit"]) for r in records)
    bar = tqdm(total=len(rows), initial=len(records), desc=f"{name} generation", unit="call",
               dynamic_ncols=True, mininterval=1, leave=name != "dev")
    with raw_path.open("a", encoding="utf-8") as journal, torch.inference_mode():
        for row in rows[len(records):]:
            ids = torch.tensor([prefix_ids(tokenizer, row["prompt"])], device=device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            generated = model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                max_new_tokens=max_new_tokens, eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id, use_cache=True,
                repetition_penalty=1.0, num_beams=1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            tokens = generated[0, ids.shape[1]:].tolist()
            text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            parse_error = None
            try:
                parsed = json.loads(text)
                if not isinstance(parsed, list):
                    raise ValueError("Expected a JSON array")
            except (ValueError, TypeError) as exc:
                parsed, parse_error = [], str(exc)
            # Only input metadata and turns are available to the assembler.
            prediction = assemble(calls[row["call_id"]], text)
            record = {"call_id": row["call_id"], "text": text, "generated_token_ids": tokens,
                      "input_tokens": ids.shape[1], "output_tokens": len(tokens),
                      "generation_seconds": elapsed, "parse_error": parse_error,
                      "discarded_facts": max(0, len(parsed) - len(prediction["facts"])),
                      "hit_token_limit": len(tokens) >= max_new_tokens and
                      (not tokens or tokens[-1] != tokenizer.eos_token_id),
                      "prediction": prediction}
            journal.write(json.dumps(record, ensure_ascii=False) + "\n")
            journal.flush()
            records.append(record)
            parse_errors += parse_error is not None
            limit_hits += bool(record["hit_token_limit"])
            bar.set_postfix(sec=f"{elapsed:.1f}", in_tok=ids.shape[1], out_tok=len(tokens),
                            facts=len(prediction["facts"]), parse_err=parse_errors,
                            limit_hit=limit_hits, refresh=False)
            bar.update(1)
    bar.close()
    if [r["call_id"] for r in records] != expected:
        raise ValueError("Incomplete predictions")
    predictions = [r["prediction"] for r in records]
    write_jsonl(output / f"{name}_predictions.jsonl", predictions)
    model.config.use_cache = False
    return predictions


def train(model, tokenizer, examples, dev_rows, gold_dev, calls, args, out, device):
    import torch
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=args.lr, weight_decay=.01, foreach=False)
    per_epoch = math.ceil(len(examples) / args.effective_batch)
    total_steps = per_epoch * args.epochs
    warmup = max(1, math.ceil(.05 * total_steps))
    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    global_step, best_score = 0, -math.inf
    from tqdm import tqdm
    # One bar over every call of every epoch; the postfix shows step, epoch, loss and lr.
    bar = tqdm(total=len(examples) * args.epochs, desc="training", unit="call",
               dynamic_ncols=True, mininterval=1)
    for epoch in range(args.epochs):
        order = list(range(len(examples)))
        random.Random(args.seed + epoch).shuffle(order)
        # Dedicated data RNG keeps order independent of adapter initialization/dropout.
        for offset in range(0, len(order), args.effective_batch):
            window = order[offset:offset + args.effective_batch]
            model.train()
            model.config.use_cache = False
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            for i in window:
                example = examples[i]
                loss = response_loss(model, example, device)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss on {example['call_id']}")
                weighted = loss * example["weight"] / len(window)
                weighted.backward()
                total_loss += weighted.detach().item()
                bar.update(1)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            global_step += 1
            log = {"step": global_step, "epoch": epoch + (offset + len(window)) / len(order),
                   "weighted_loss": total_loss, "grad_norm": float(grad_norm),
                   "lr": scheduler.get_last_lr()[0]}
            with (out/"training_log.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(log) + "\n")
            bar.set_postfix(step=f"{global_step}/{total_steps}", epoch=f"{log['epoch']:.2f}",
                            loss=f"{total_loss:.4f}", lr=f"{log['lr']:.2e}",
                            gnorm=f"{log['grad_norm']:.2f}", refresh=False)
            if global_step == 1 or global_step % 10 == 0:
                tqdm.write(json.dumps(log))
            epoch_step = offset // args.effective_batch + 1
            if epoch_step in {math.ceil(per_epoch / 2), per_epoch}:
                folder = out / f"dev_step_{global_step:06d}"
                folder.mkdir()
                predictions = predict(model, tokenizer, dev_rows, calls, folder, "dev",
                                      args.max_new_tokens, device)
                metrics = score(gold_dev, predictions)
                write_json(folder/"dev_metrics.json", metrics)
                official = metrics["official"]
                quality = (official["temporal_recall"] or 0) + (official["state_accuracy"] or 0)
                tqdm.write(f"Dev step {global_step}: {metrics}")
                if quality > best_score:
                    best_score = quality
                    model.save_pretrained(out/"adapter_best", safe_serialization=True)
                    write_json(out/"checkpoint_selection.json", {
                        "step": global_step, "score": quality,
                        "rule": "max temporal_recall + state_accuracy on common dev; earliest tie",
                        "metrics": metrics})
    bar.close()
    model.save_pretrained(out/"adapter_last", safe_serialization=True)


def main(version):
    parser = argparse.ArgumentParser(description=f"Qwen3-0.6B LoRA on SFT {version}")
    parser.add_argument("--gpu", default="0" if version == "v1" else "1",
                        help="Physical index or GPU UUID; set before importing torch")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--effective-batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-seq-length", type=int, default=16384,
                        help="Hard safety limit, never truncates inputs or targets")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--attention", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument("--preflight-only", action="store_true", help="Stdlib data and oracle checks")
    parser.add_argument("--smoke", action="store_true", help="16 train / 4 dev / 4 Val, one update")
    parser.add_argument("--evaluate-only", action="store_true", help="Resume Val from saved best adapter")
    args = parser.parse_args()
    if min(args.epochs, args.effective_batch, args.max_seq_length, args.max_new_tokens) < 1 or args.lr <= 0:
        parser.error("Training parameters must be positive")
    if args.device == "cpu" and not args.smoke and not args.preflight_only:
        parser.error("CPU execution is limited to --smoke")
    data, manifest, oracle = preflight()
    print(f"Data checks passed; oracle: {manifest['oracle']}", flush=True)
    if args.preflight_only:
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import LoraConfig, PeftModel, get_peft_model
    device = torch.device(args.device)
    if args.device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Select exactly one available GPU with --gpu")
        # Also catches a wheel missing sm_70 support on a V100.
        (torch.ones((16, 16), device=device) @ torch.ones((16, 16), device=device)).sum().item()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    rows, dev, val = data[version], data["dev"], data["val"]
    gold_dev, gold_val = data["gold_dev"], data["gold_val"]
    if args.smoke:
        rows, dev, val = rows[:16], dev[:4], val[:4]
        gold_dev, gold_val = gold_dev[:4], gold_val[:4]
        args.epochs, args.effective_batch = 1, 16
    from tqdm import tqdm
    encoded = {key: [encode(tokenizer, row) for row in tqdm(
        data[key], desc=f"tokenize {key}", unit="call", dynamic_ncols=True, mininterval=1)]
        for key in ("v1", "v2", "dev", "val")}
    lengths = {key: {"max_total": max(len(r["input_ids"]) for r in values),
                     "max_target": max(len(r["input_ids"])-r["response_start"] for r in values)}
               for key, values in encoded.items()}
    print(f"Token lengths (all data): {lengths}", flush=True)
    # Same check over BOTH versions prevents length-based differences in fit membership.
    too_long = [r["call_id"] for values in encoded.values() for r in values
                if len(r["input_ids"]) > args.max_seq_length]
    if too_long:
        raise ValueError(f"No truncation allowed. Increase --max-seq-length; IDs: {too_long[:20]}")
    if max(v["max_target"] for v in lengths.values()) > args.max_new_tokens:
        raise ValueError("--max-new-tokens cannot represent the longest reference response")
    out = (args.output or ROOT/"outputs"/f"qwen3_06b_lora_{version}_seed{args.seed}{'_smoke' if args.smoke else ''}").resolve()
    config = {"version": version, "model": MODEL, "revision": REVISION, "system_prompt": SYSTEM,
              "seed": args.seed, "epochs": args.epochs, "lr": args.lr,
              "effective_batch": args.effective_batch, "microbatch": 1, "dtype": "float32",
              "attention": args.attention, "max_seq_length": args.max_seq_length,
              "max_new_tokens": args.max_new_tokens, "smoke": args.smoke,
              "lora": {"r": 64, "lora_alpha": 128, "lora_dropout": .05},
              "lengths": lengths, "data_files": manifest["files"]}
    if args.evaluate_only:
        previous = json.loads((out/"run_config.json").read_text(encoding="utf-8"))
        if any(previous.get(k) != v for k, v in config.items()):
            raise ValueError("Evaluation arguments/data differ from saved run_config.json")
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out/"run_config.json", config)
        write_json(out/"data_manifest.json", manifest)
        write_json(out/"oracle_metrics.json", manifest["oracle"])
        write_jsonl(out/"oracle_predictions.jsonl", oracle)
        write_jsonl(out/"gold_dev.jsonl", gold_dev)
        write_jsonl(out/"gold_val.jsonl", gold_val)
        tokenizer.save_pretrained(out/"tokenizer")
        (out/"requirements.freeze.txt").write_text("\n".join(sorted(
            f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())) + "\n",
            encoding="utf-8")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.float32,
        attn_implementation=args.attention, use_safetensors=True)
    if args.max_seq_length > min(base.config.max_position_embeddings, 32768):
        raise ValueError("Requested sequence length exceeds the supported context")
    if any(len(prefix_ids(tokenizer, row["prompt"])) + args.max_new_tokens >
           min(base.config.max_position_embeddings, 32768) for row in dev + val):
        raise ValueError("Prompt plus generation budget exceeds the model context")
    calls = {r["call_id"]: without_gold(r) for r in data["gold_train"] + data["gold_val"]}
    started = time.perf_counter()
    if not args.evaluate_only:
        set_seed(args.seed)
        model = get_peft_model(base, LoraConfig(
            task_type="CAUSAL_LM", r=64, lora_alpha=128, lora_dropout=.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        write_json(out/"initial_adapter.json", {"sha256": adapter_hash(model)})
        write_json(out/"parameters.json", {
            "total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "trainable_names": [n for n,p in model.named_parameters() if p.requires_grad]})
        model.to(device)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        selected_ids = set(index(rows))
        examples = [r for r in encoded[version] if r["call_id"] in selected_ids]
        train(model, tokenizer, examples, dev, gold_dev, calls, args, out, device)
        write_json(out/"training_resources.json", {
            "seconds": time.perf_counter()-started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else None,
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"})
        del model, base
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        base = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, torch_dtype=torch.float32,
            attn_implementation=args.attention, use_safetensors=True)
    # Reload the selected adapter from disk before final inference.
    model = PeftModel.from_pretrained(base, out/"adapter_best").to(device)
    predictions = predict(model, tokenizer, val, calls, out, "val", args.max_new_tokens, device)
    metrics = score(gold_val, predictions)
    write_json(out/"val_metrics.json", metrics)
    print(f"Completed {version}: {out}\n{json.dumps(metrics, ensure_ascii=False, indent=2)}", flush=True)
