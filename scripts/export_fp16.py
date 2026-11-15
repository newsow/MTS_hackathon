"""Write an fp16 copy of a saved full model (+ Qwen3 tokenizer) for sharing; the source is only read.

Run it yourself on the server:
    python scripts/export_fp16.py /srv/mlteam/artifacts/FT_converter_V4_3ep/model_best /srv/mlteam/release/FT_converter_V4_3ep_fp16

fp32 master weights are 2.4 GB (over Telegram's 2 GB limit); our generation already runs in fp16,
so the copy gives the same answers. The copy is checked: same tensors and shapes, loads with transformers.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, REVISION = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def main(src, dst):
    src, dst = Path(src), Path(dst)
    if not (src / "model.safetensors").exists():
        sys.exit(f"STOP: no model.safetensors in {src}")
    if dst.exists():
        sys.exit(f"STOP: {dst} already exists")
    dst.mkdir(parents=True)
    w = load_file(str(src / "model.safetensors"))
    half = {k: (t.to(torch.float16) if t.is_floating_point() else t).contiguous() for k, t in w.items()}
    save_file(half, str(dst / "model.safetensors"), metadata={"format": "pt"})
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg["torch_dtype"] = "float16"
    (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if (src / "generation_config.json").exists():
        shutil.copy2(src / "generation_config.json", dst / "generation_config.json")
    AutoTokenizer.from_pretrained(MODEL, revision=REVISION).save_pretrained(dst)
    n = sum(t.numel() for t in w.values())
    back = load_file(str(dst / "model.safetensors"))
    assert back.keys() == w.keys() and all(back[k].shape == w[k].shape for k in w), "tensor mismatch"
    m = AutoModelForCausalLM.from_pretrained(dst, torch_dtype=torch.float16)
    loaded = sum(p.numel() for p in m.parameters())
    (dst / "SOURCE.txt").write_text(
        f"fp16 copy of {src}\nsource fp32 model.safetensors sha256 {sha(src / 'model.safetensors')}\n"
        f"fp16 model.safetensors sha256 {sha(dst / 'model.safetensors')}\n"
        f"tensors {len(w)}, parameters {n:,} (loaded with transformers: {loaded:,})\n"
        f"tokenizer: {MODEL} @ {REVISION}\n", encoding="utf-8")
    print((dst / "SOURCE.txt").read_text(encoding="utf-8"))
    for p in sorted(dst.iterdir()):
        print(f"{p.stat().st_size / 2**20:9.1f} MB  {p.name}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
