"""B1 LoRA / B2 full SFT, completion-only loss, generation-based checkpoint selection."""
from __future__ import annotations
import argparse
import math
import random
import time
from pathlib import Path
from .common import (account_id, fresh_dir, load_json, provenance, read_jsonl,
                     save_json, sha256, write_jsonl)
from .codec import VERSION, encode
from .evaluate import score_calls
from .inference import predict_call
from .modeling import choose_device, load_model
from .prompts import supervised_record


class CompletionCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        import torch
        length = max(len(f["input_ids"]) for f in features)
        result = {}
        for key, pad in (("input_ids", self.pad_token_id), ("attention_mask", 0), ("labels", -100)):
            result[key] = torch.tensor([f[key] + [pad] * (length-len(f[key])) for f in features], dtype=torch.long)
        return result


class Records:
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]


def load_prepared(directory):
    directory = Path(directory)
    m = load_json(directory / "manifest.json")
    if m["codec"] != VERSION:
        raise ValueError("Prepared targets use a different codec; prepare again")
    for name, expected in m["files"].items():
        if sha256(directory / name) != expected:
            raise ValueError(f"Prepared file changed: {name}")
    train, dev = (read_jsonl(directory / f"{label}.jsonl") for label in ("train", "dev"))
    if not train or not dev or {account_id(c) for c in train} & {account_id(c) for c in dev}:
        raise ValueError("Train and dev must be nonempty and account-disjoint")
    targets = {}
    for label, calls in (("train", train), ("dev", dev)):
        rows = read_jsonl(directory / f"{label}.targets.jsonl")
        if {r["call_id"] for r in rows} != {c["call_id"] for c in calls}:
            raise ValueError(f"Target ID mismatch: {label}")
        targets.update({r["call_id"]: r["target"] for r in rows})
        for c in calls:
            if targets[c["call_id"]] != encode(c):
                raise ValueError(f"Stale/incorrect target: {c['call_id']}")
    return train, dev, targets, m


def run_training(config, data, output, device="cuda", base_model=None, max_steps=-1,
                 train_limit=None, eval_limit=None, eval_steps=None, resume=None):
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments
    if config["method"] not in ("lora", "full"):
        raise ValueError("Only B1/B2 can be trained")
    device = choose_device(device)
    if device == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU per run with CUDA_VISIBLE_DEVICES; implicit DataParallel is not supported")
    if config.get("mixed_precision", "no") not in ("no", "fp16"):
        raise ValueError("Supported mixed_precision: no or fp16")
    if config.get("mixed_precision") == "fp16" and device != "cuda":
        raise ValueError("FP16 mixed precision requires CUDA")
    for value in (train_limit, eval_limit, eval_steps):
        if value is not None and value <= 0:
            raise ValueError("Limits/steps must be positive")
    train, dev, targets, manifest = load_prepared(data)
    dev = sorted(dev, key=lambda c: c["call_id"])
    random.Random(config["seed"]).shuffle(dev)
    dev = dev[:eval_limit or config["eval_limit"]]
    if train_limit:
        train = train[:train_limit]
    signature = {"config": config, "data_manifest_sha256": sha256(Path(data) / "manifest.json"),
                 "base_model": str(base_model) if base_model else None, "device": device,
                 "max_steps": max_steps, "train_limit": train_limit, "eval_limit": eval_limit,
                 "eval_steps": eval_steps, "code_sha256": provenance()["code_sha256"]}
    out = Path(output)
    if resume:
        if load_json(out / "signature.json") != signature:
            raise ValueError("Resume requires the same code, config, data, device and CLI limits as the original run")
        if not Path(resume, "trainer_state.json").is_file():
            raise ValueError("Resume path is not a Trainer checkpoint")
        if Path(resume).resolve().parent != out.resolve():
            raise ValueError("Resume checkpoint must belong to this run directory")
        if (out / "final").exists():
            raise ValueError("This run is already finalized; create a new run instead")
    else:
        out = fresh_dir(out)
        save_json(out / "signature.json", signature)
    save_json(out / "status.json", {"status": "running", "resumed_from": resume})
    model, tokenizer, model_meta = load_model(config, base_model, device, training=True)
    if config["method"] == "lora":
        from peft import LoraConfig, TaskType, get_peft_model
        model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM,
            r=config["lora_rank"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"],
            target_modules="all-linear", bias="none", revision=model_meta["resolved_revision"]))
    model.config.use_cache = False
    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rows, dropped, lengths = [], [], []
    for c in train:
        record = supervised_record(tokenizer, c, targets[c["call_id"]], config["max_length"], config["prompt_mode"])
        if record is None:
            dropped.append(c["call_id"])
        else:
            rows.append(record)
            lengths.append(len(record["input_ids"]))
    if dropped and config.get("oversize_training", "error") != "skip":
        raise ValueError(f"{len(dropped)} targets exceed max_length; see/raise context length")
    if not rows:
        raise ValueError("No training examples fit context; cannot train")
    prep = {"input_train_calls": len(train), "used_train_calls": len(rows), "skipped_oversize_call_ids": dropped,
            "train_token_lengths": {"min": min(lengths), "max": max(lengths), "mean": sum(lengths)/len(lengths)},
            "dev_call_ids": [c["call_id"] for c in dev], "data_manifest": manifest,
            "parameters": n_total, "trainable_parameters": n_trainable, "base_model": model_meta,
            "environment": provenance()}
    save_json(out / "preflight.json", prep)
    update_steps = math.ceil(math.ceil(len(rows) / config["batch_size"]) / config["gradient_accumulation_steps"])
    interval = eval_steps or max(1, math.ceil(update_steps / 2))
    if max_steps > 0:
        interval = min(interval, max_steps)
    args = TrainingArguments(output_dir=str(out), num_train_epochs=config["epochs"], max_steps=max_steps,
        per_device_train_batch_size=config["batch_size"], gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"], warmup_ratio=config["warmup_ratio"],
        weight_decay=config["weight_decay"], lr_scheduler_type="cosine", optim="adamw_torch", max_grad_norm=1.0,
        gradient_checkpointing=config["gradient_checkpointing"], gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=config.get("mixed_precision") == "fp16", bf16=False, use_cpu=device == "cpu",
        eval_strategy="steps", save_strategy="steps", eval_steps=interval, save_steps=interval,
        load_best_model_at_end=True, metric_for_best_model="selection_score", greater_is_better=True,
        save_total_limit=config["save_total_limit"], save_safetensors=True, logging_steps=min(10, interval),
        report_to=[], seed=config["seed"], data_seed=config["seed"], dataloader_num_workers=0,
        dataloader_pin_memory=device == "cuda", remove_unused_columns=False, label_names=["labels"])

    class GenerationTrainer(Trainer):
        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            predictions, diagnostics = [], []
            start = time.perf_counter()
            for c in dev:
                pred, diag = predict_call(self.model, tokenizer, c, config)
                predictions.append(pred)
                diagnostics.append(diag)
            score = score_calls(dev, predictions)
            selection = score["diagnostic_exact"][config["selection_metric"]]
            metrics = {f"{metric_key_prefix}_selection_score": selection,
                       f"{metric_key_prefix}_runtime": time.perf_counter() - start}
            metrics.update({f"{metric_key_prefix}_{k}": v for k,v in score["official"].items() if isinstance(v, (float,int))})
            folder = out / "dev_evaluations" / f"step-{self.state.global_step}"
            write_jsonl(folder / "predictions.jsonl", predictions)
            write_jsonl(folder / "generations.jsonl", diagnostics)
            save_json(folder / "metrics.json", score)
            self.log(metrics)
            self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
            return metrics

    class EvaluateFinalStep(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= state.max_steps:
                control.should_evaluate = True
                control.should_save = True
            return control

    trainer = GenerationTrainer(model=model, args=args, train_dataset=Records(rows),
        eval_dataset=Records(rows[:1]), data_collator=CompletionCollator(tokenizer.pad_token_id), processing_class=tokenizer)
    trainer.add_callback(EvaluateFinalStep())
    if trainer.accelerator.num_processes != 1:
        raise ValueError("Use one process/GPU per baseline. DDP is not implemented for generation evaluation.")
    start = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=resume)
    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError("No evaluated checkpoint was saved; no final model can be selected")
    final = out / "final"
    trainer.save_model(str(final))
    tokenizer.save_pretrained(final)
    save_json(final / "baseline_config.json", config)
    save_json(final / "provenance.json", {"base_model": model_meta, "environment": provenance(), "signature": signature})
    report = {"baseline": config["baseline"], "method": config["method"], "training_seconds_this_invocation_including_dev": time.perf_counter()-start,
              "resumed_from": resume,
              "trainer_metrics": result.metrics, "best_checkpoint": trainer.state.best_model_checkpoint,
              "best_metric": trainer.state.best_metric, "selection_metric": "diagnostic_exact."+config["selection_metric"],
              "eval_save_steps": interval, "effective_batch_size": config["batch_size"]*config["gradient_accumulation_steps"],
              "parameters": n_total, "trainable_parameters": n_trainable, "log_history": trainer.state.log_history,
              "final": str(final), "base_model": model_meta}
    save_json(out / "training_report.json", report)
    save_json(out / "status.json", {"status": "complete", "best_checkpoint": trainer.state.best_model_checkpoint})
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--model", help="Optional base checkpoint, also useful for local smoke tests")
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--train-limit", type=int)
    p.add_argument("--eval-limit", type=int)
    p.add_argument("--eval-steps", type=int)
    p.add_argument("--resume-from-checkpoint")
    a = p.parse_args()
    result = run_training(load_json(a.config), a.data, a.output, a.device, a.model,
        a.max_steps, a.train_limit, a.eval_limit, a.eval_steps, a.resume_from_checkpoint)
    print(f"Saved selected model: {result['final']}")


if __name__ == "__main__":
    main()
