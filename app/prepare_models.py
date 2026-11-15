"""Stage a local adapter; optionally download the pinned base for offline deployment."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=ROOT.parent / "research/dpo_tabpo/inputs/R3f_lora_v3_fast/model_best")
    parser.add_argument("--download-base", action="store_true")
    args = parser.parse_args()
    config = args.adapter / "adapter_config.json"
    weights = args.adapter / "adapter_model.safetensors"
    if not config.is_file() or not weights.is_file():
        parser.error("Adapter must contain adapter_config.json and adapter_model.safetensors; pass --adapter PATH")
    from service.vendor.prompt import MODEL, REVISION
    metadata = json.loads(config.read_text())
    if metadata.get("base_model_name_or_path") != MODEL:
        parser.error(f"Expected an adapter for {MODEL}; got {metadata.get('base_model_name_or_path')}")
    target = ROOT / "models/adapter"
    target.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for source in (config, weights):
        digest = sha256(source)
        dest = target / source.name
        if dest.exists():
            if sha256(dest) != digest:
                parser.error(f"Refusing to overwrite a different adapter: {dest}. Use another models directory.")
        else:
            shutil.copyfile(source, dest)
        hashes[source.name] = digest
    (target / "deployment.json").write_text(json.dumps({
        "base_model": MODEL, "revision": REVISION, "adapter_source": str(args.adapter.resolve()),
        "sha256": hashes}, indent=2) + "\n")
    print(f"Adapter ready: {target}")
    if args.download_base:
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL, revision=REVISION, local_dir=ROOT / "models/base",
                          allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
        print("Base ready. Set MODEL_PATH=/models/base and OFFLINE=true for Docker.")


if __name__ == "__main__":
    main()
