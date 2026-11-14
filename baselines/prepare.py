"""python -m baselines.prepare --output baselines/work/prepared"""
from __future__ import annotations
import argparse
import random
from .common import DATA, account_id, fresh_dir, provenance, read_jsonl, save_json, sha256, write_jsonl
from .codec import VERSION, encode


def split_accounts(calls, dev_fraction=0.1, seed=42):
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between 0 and 1")
    accounts = sorted({account_id(c) for c in calls})
    if len(accounts) < 2:
        raise ValueError("Need at least two accounts")
    random.Random(seed).shuffle(accounts)
    n = max(1, min(len(accounts)-1, round(len(accounts) * dev_fraction)))
    dev_ids = set(accounts[:n])
    return ([c for c in calls if account_id(c) not in dev_ids],
            [c for c in calls if account_id(c) in dev_ids])


def prepare(train_path, output, seed=42, dev_fraction=0.1):
    calls = read_jsonl(train_path)
    train, dev = split_accounts(calls, dev_fraction, seed)
    # Validate every target before creating an output directory.
    targets = {c["call_id"]: encode(c) for c in calls}
    out = fresh_dir(output)
    for label, rows in (("train", train), ("dev", dev)):
        write_jsonl(out / f"{label}.jsonl", rows)
        write_jsonl(out / f"{label}.targets.jsonl", ({"call_id": c["call_id"], "target": targets[c["call_id"]]} for c in rows))
    manifest = {"source": str(train_path), "source_sha256": sha256(train_path), "seed": seed,
                "dev_account_fraction": dev_fraction, "codec": VERSION,
                "train_calls": len(train), "dev_calls": len(dev),
                "train_accounts": sorted({account_id(c) for c in train}),
                "dev_accounts": sorted({account_id(c) for c in dev}),
                "files": {p.name: sha256(p) for p in sorted(out.glob("*.jsonl"))}, "environment": provenance()}
    save_json(out / "manifest.json", manifest)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", default=str(DATA / "train.jsonl"))
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dev-fraction", type=float, default=0.1)
    a = p.parse_args()
    m = prepare(a.train, a.output, a.seed, a.dev_fraction)
    print(f"Prepared {m['train_calls']} train / {m['dev_calls']} dev calls; accounts disjoint.")


if __name__ == "__main__":
    main()
