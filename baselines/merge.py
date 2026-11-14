"""Merge a B1 adapter into its base once, for deployment/inference."""
import argparse
from pathlib import Path
from .common import fresh_dir, load_json, save_json, provenance
from .modeling import load_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    if not Path(a.adapter, "adapter_config.json").is_file():
        raise ValueError("Expected PEFT adapter directory")
    config = load_json(Path(a.adapter) / "baseline_config.json")
    config["merge_adapter_for_inference"] = True
    out = fresh_dir(a.output)
    model, tokenizer, meta = load_model(config, a.adapter, a.device)
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    save_json(out / "baseline_config.json", config)
    save_json(out / "provenance.json", {"source": a.adapter, "model": meta, "environment": provenance()})
    print(f"Merged adapter saved to {out}")


if __name__ == "__main__":
    main()
