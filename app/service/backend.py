"""The training prompt and inference contract, without importing training code."""
from dataclasses import dataclass
from pathlib import Path

from .vendor.dates import WEEKDAYS, parse_iso
from .vendor.lines import SYSTEM_LINES
from .vendor.prompt import SYSTEM


class InputTooLong(ValueError):
    pass


@dataclass
class Generation:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    truncated: bool = False


def build_prompt(call):
    date = parse_iso(call["started_at"])
    lines = [f"DATE: {date.date().isoformat()} ({WEEKDAYS[date.weekday()]})"]
    lines.extend(f"[{t['idx']}] {'O' if t['speaker'] == 'operator' else 'C'}: {t['text']}"
                 for t in call["turns"])
    return "\n".join(lines)


class TransformersBackend:
    def __init__(self, settings):
        self.settings = settings
        self.device = settings.device
        self.model = self.tokenizer = None
        self.parameters = None
        self.dtype = None

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        s = self.settings
        if s.adapter_path and not (Path(s.adapter_path) / "adapter_config.json").is_file():
            raise ValueError("ADAPTER_PATH must contain adapter_config.json; see README")
        torch.set_num_threads(s.threads)
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable; use DEVICE=cpu")
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS requires native macOS execution; use DEVICE=cpu in Docker")
        kwargs = {"local_files_only": s.offline, "trust_remote_code": False}
        if not Path(s.model_path).is_dir() and s.revision:
            kwargs["revision"] = s.revision
        self.tokenizer = AutoTokenizer.from_pretrained(s.model_path, **kwargs)
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(
            s.model_path, torch_dtype=dtype, attn_implementation="sdpa",
            low_cpu_mem_usage=True, use_safetensors=True, **kwargs)
        if s.adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(
                self.model, s.adapter_path, is_trainable=False,
                local_files_only=True).merge_and_unload()
        self.model.to(self.device).eval()
        self.parameters = sum(p.numel() for p in self.model.parameters())
        self.dtype = str(dtype).removeprefix("torch.")

    def generate(self, call):
        import torch

        s = self.settings
        ids = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM if s.response_format == "json" else SYSTEM_LINES},
             {"role": "user", "content": build_prompt(call)}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False)
        context = getattr(self.model.config, "max_position_embeddings", 32768)
        limit = min(s.max_input_tokens, context - s.max_new_tokens)
        if len(ids) > limit:
            raise InputTooLong(f"Input has {len(ids)} tokens; limit is {limit}. Split the call explicitly.")
        inputs = torch.tensor([ids], device=self.device)
        with torch.inference_mode():
            output = self.model.generate(
                inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
                temperature=None, top_p=None, top_k=None,
                max_new_tokens=s.max_new_tokens, use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id)
        tokens = output[0, len(ids):].tolist()
        eos = self.model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos or self.tokenizer.eos_token_id]
        truncated = len(tokens) >= s.max_new_tokens and tokens[-1] not in eos_ids
        return Generation(self.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                          len(ids), len(tokens), truncated)
