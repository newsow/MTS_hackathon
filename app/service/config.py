"""Deployment configuration. The portable default is CPU inference."""
import os
from dataclasses import dataclass

from .vendor.prompt import MODEL, REVISION


@dataclass(frozen=True)
class Settings:
    backend: str = "transformers"
    model_path: str = MODEL
    revision: str = REVISION
    adapter_path: str = "models/adapter"
    response_format: str = "json"
    device: str = "cpu"
    offline: bool = False
    max_input_tokens: int = 12288
    max_new_tokens: int = 1024
    threads: int = 4
    hybrid: bool = True
    other_type_policy: str = "conservative"

    def __post_init__(self):
        for name, allowed in {
            "backend": {"transformers", "rules"},
            "response_format": {"json", "lines"},
            "device": {"cpu", "cuda", "mps", "auto"},
            "other_type_policy": {"preserve", "conservative", "strict"},
        }.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"Invalid {name}: {getattr(self, name)}")
        if min(self.threads, self.max_input_tokens, self.max_new_tokens) < 1:
            raise ValueError("Token limits and threads must be positive")

    @classmethod
    def from_env(cls):
        mapping = {"backend": "BACKEND", "model_path": "MODEL_PATH",
                   "revision": "MODEL_REVISION", "adapter_path": "ADAPTER_PATH",
                   "response_format": "RESPONSE_FORMAT", "device": "DEVICE",
                   "offline": "OFFLINE", "max_input_tokens": "MAX_INPUT_TOKENS",
                   "max_new_tokens": "MAX_NEW_TOKENS", "threads": "TORCH_THREADS",
                   "hybrid": "HYBRID", "other_type_policy": "OTHER_TYPE_POLICY"}
        defaults = cls()
        values = {}
        for name, env in mapping.items():
            if env not in os.environ:
                continue
            raw = os.environ[env]
            default = getattr(defaults, name)
            if isinstance(default, bool):
                if raw.lower() not in {"true", "false", "1", "0"}:
                    raise ValueError(f"{env} must be true/false or 1/0")
                values[name] = raw.lower() in {"true", "1"}
            elif isinstance(default, int):
                values[name] = int(raw)
            else:
                values[name] = raw
        return cls(**values)
