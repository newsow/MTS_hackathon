from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path):
    records, seen = [], set()
    with Path(path).open(encoding="utf-8-sig") as f:
        for line, text in enumerate(f, 1):
            if not text.strip():
                continue
            try:
                item = json.loads(text)
                cid = item["call_id"]
                if not isinstance(cid, str) or not cid or cid in seen:
                    raise ValueError(f"invalid/duplicate call_id: {cid!r}")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
            seen.add(cid)
            records.append(item)
    return records


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fresh_dir(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output is not empty: {path}. Choose a new run directory.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def provenance():
    versions = {}
    for package in ("torch", "transformers", "peft", "accelerate", "tokenizers", "safetensors", "psutil"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions,
            "code_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            "official_evaluator_sha256": sha256(DATA / "case_metrics.py")}


def account_id(call):
    return (call.get("series") or {}).get("account_id") or call["call_id"].split(":call", 1)[0]


def public_call(call):
    """Explicit input allowlist: gold facts and arbitrary extra keys never reach prompts."""
    from datetime import datetime
    datetime.fromisoformat(call["started_at"])
    out = {k: call[k] for k in ("call_id", "started_at", "duration_sec", "series", "noise_level") if k in call}
    seen, turns = set(), []
    for t in call["turns"]:
        if type(t["idx"]) is not int or t["idx"] < 0 or t["idx"] in seen:
            raise ValueError(f"Invalid/duplicate turn idx in {call['call_id']}")
        if t["speaker"] not in ("operator", "client") or not isinstance(t["text"], str):
            raise ValueError(f"Invalid turn in {call['call_id']}")
        seen.add(t["idx"])
        turns.append({k: t[k] for k in ("idx", "speaker", "text")})
    out["turns"] = turns
    return out
