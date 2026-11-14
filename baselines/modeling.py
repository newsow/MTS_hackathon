from __future__ import annotations
from pathlib import Path
from .common import load_json


def choose_device(requested="auto"):
    import torch
    device = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use a CUDA PyTorch build on GPU, or explicitly --device cpu for a smoke test.")
    if device not in ("cpu", "cuda"):
        raise ValueError("Supported devices: auto, cpu, cuda")
    return device


def setup(config):
    import torch
    from transformers import set_seed
    torch.set_num_threads(config.get("cpu_threads", 4))
    set_seed(config["seed"])


def load_model(config, checkpoint=None, device="auto", training=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = choose_device(device)
    setup(config)
    name = str(checkpoint or config["model_name"])
    adapter = Path(name, "adapter_config.json").is_file()
    if training and adapter:
        raise ValueError("Train from a base/full model; use --resume-from-checkpoint for a training checkpoint")
    revision = config.get("revision", "main") if not Path(name).exists() else None
    if adapter:
        from peft import PeftConfig
        pc = PeftConfig.from_pretrained(name)
        base, revision = pc.base_model_name_or_path, pc.revision
    else:
        base = name
    dtype_name = config.get("dtype", "float32")
    if dtype_name not in ("float32", "float16", "bfloat16"):
        raise ValueError("dtype must be float32, float16 or bfloat16")
    if dtype_name == "bfloat16" and device == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 unsupported on this GPU (including V100); use float32 or fp16 mixed precision")
    if training and dtype_name != "float32":
        raise ValueError("Training loads FP32 master weights. For mixed precision set mixed_precision=fp16 in config.")
    tokenizer = AutoTokenizer.from_pretrained(name, revision=None if adapter else revision, trust_remote_code=False)
    if tokenizer.eos_token_id is None or not tokenizer.chat_template:
        raise ValueError("Tokenizer must define EOS and a chat template")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, revision=revision, trust_remote_code=False,
        dtype=getattr(torch, dtype_name), attn_implementation=config.get("attention", "sdpa"))
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, name)
        if config.get("merge_adapter_for_inference", True):
            model = model.merge_and_unload()
    model.to(device)
    if not training:
        model.eval()
    meta = {"checkpoint": name, "base": str(base), "requested_revision": revision,
            "resolved_revision": getattr(model.config, "_commit_hash", None), "device": device,
            "dtype": str(next(model.parameters()).dtype), "adapter_loaded": adapter,
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU"}
    return model, tokenizer, meta
