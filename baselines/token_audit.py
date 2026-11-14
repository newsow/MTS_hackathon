"""Inspect REAL Qwen tokenizer lengths and parameter count without downloading model weights."""
import argparse
from pathlib import Path
from .codec import encode
from .common import DATA, load_json, provenance, read_jsonl, save_json
from .prompts import prompt_ids


def main():
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    cfg = load_json(Path(__file__).parent / "B1" / "config.json")
    p.add_argument("--revision", default=cfg["revision"])
    p.add_argument("--prepared", help="Also audit the account-disjoint internal split")
    p.add_argument("--cache-dir", default="baselines/work/hf-cache")
    p.add_argument("--output", default="baselines/reports/token_audit.json")
    a = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(a.model, revision=a.revision, cache_dir=a.cache_dir, trust_remote_code=False)
    config = AutoConfig.from_pretrained(a.model, revision=a.revision, cache_dir=a.cache_dir, trust_remote_code=False)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
    model.tie_weights()
    params = sum(p.numel() for p in model.parameters())
    from peft import LoraConfig, TaskType, get_peft_model
    lora = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=cfg["lora_rank"],
        lora_alpha=cfg["lora_alpha"], target_modules="all-linear", bias="none"))
    lora_parameters = sum(p.numel() for p in lora.parameters() if p.requires_grad)
    def stats(values):
        values = sorted(values)
        return {"min": values[0], "p50": values[len(values)//2], "p95": values[int((len(values)-1)*.95)], "max": values[-1]}
    report = {"kind": "real_tokenizer_and_meta_model_only_NO_weights_or_quality", "model": a.model,
              "resolved_revision": config._commit_hash, "parameters": params, "lora_trainable_parameters": lora_parameters,
              "lora_total_unmerged_parameters": params+lora_parameters,
              "raw_weight_GB": {"fp32": params*4/1e9, "fp16": params*2/1e9, "int8_ideal": params/1e9, "int4_ideal": params/2e9},
              "environment": provenance(), "splits": {}}
    paths = {label: DATA / f"{label}.jsonl" for label in ("train", "val")}
    if a.prepared:
        paths.update({f"internal_{label}": Path(a.prepared) / f"{label}.jsonl" for label in ("train", "dev")})
    for label, path in paths.items():
        calls = read_jsonl(path)
        sft, fewshot, targets, oversize_ids = [], [], [], []
        for c in calls:
            sft.append(len(prompt_ids(tokenizer, c, "sft")))
            fewshot.append(len(prompt_ids(tokenizer, c, "fewshot")))
            targets.append(len(tokenizer.encode(encode(c), add_special_tokens=False))+1)
            if sft[-1]+targets[-1] > cfg["max_length"]:
                oversize_ids.append(c["call_id"])
        report["splits"][label] = {"calls": len(calls), "sft_prompt_tokens": stats(sft), "fewshot_prompt_tokens": stats(fewshot),
            "target_tokens_including_eos": stats(targets), "training_total_tokens": stats([x+y for x,y in zip(sft,targets)]),
            "training_over_context": len(oversize_ids), "oversize_training_call_ids": oversize_ids,
            "targets_over_max_new_tokens": sum(x > cfg["max_new_tokens"] for x in targets),
            "sft_calls_needing_windows": sum(x+cfg["max_new_tokens"] > cfg["max_length"] for x in sft),
            "fewshot_calls_needing_windows": sum(x+cfg["max_new_tokens"] > cfg["max_length"] for x in fewshot)}
    save_json(a.output, report)
    print(f"Tokenizer audit complete; {params} parameters, no model weights downloaded. {a.output}")


if __name__ == "__main__":
    main()
