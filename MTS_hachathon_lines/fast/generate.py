"""Batched greedy generation with a resumable journal.

Prompts are sorted longest first and packed into batches under a token budget, padded
on the left so every answer starts at the same position. Output records keep Emil's
fields (training/train_lora.py: predict) plus batch information and the salvage status.
"""
import json
import time
from pathlib import Path

from fast.salvage import salvage
from fast.data import prefix_ids, system_for
from fast.lines import from_lines
from src.rules.assemble import assemble
from training.data import write_jsonl


def make_batches(lengths, max_batch, token_budget):
    """Group indices sorted by length (descending) so batch * longest <= token_budget."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    batches, current = [], []
    for i in order:
        longest = lengths[current[0]] if current else lengths[i]
        if current and (len(current) >= max_batch or (len(current) + 1) * longest > token_budget):
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


def _load_journal(raw_path, expected_ids):
    done = {}
    if not raw_path.exists():
        return done
    lines = raw_path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            continue  # a crash may leave one partial last line; regenerate that call
        done[record["call_id"]] = record
    unknown = set(done) - set(expected_ids)
    if unknown:
        raise ValueError(f"{raw_path} holds calls from another split: {sorted(unknown)[:5]}")
    write_jsonl(raw_path, list(done.values()))  # drop the partial line, if any
    return done


def generate(model, tokenizer, rows, calls, out_dir, name, *, device, max_new_tokens=1024,
             max_batch=16, token_budget=40000, fp16=True, salvage_json=True, min_new_tokens=0,
             fmt="json"):
    """Generate answers for rows, assemble official facts, return predictions in row order."""
    import torch
    from tqdm import tqdm

    system = system_for(fmt)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"{name}_raw_predictions.jsonl"
    order = [row["call_id"] for row in rows]
    done = _load_journal(raw_path, order)
    if any(record.get("format", "json") != fmt for record in done.values()):
        raise ValueError("Prediction journal uses another response format; use a new output folder")
    todo = [row for row in rows if row["call_id"] not in done]
    prefixes = [prefix_ids(tokenizer, row["prompt"], system) for row in todo]
    batches = make_batches([len(p) for p in prefixes], max_batch, token_budget)

    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    was_training, cache_flag = model.training, model.config.use_cache
    model.eval()
    model.config.use_cache = True
    parse_errors = sum(r["parse_error"] is not None for r in done.values())
    limit_hits = sum(bool(r["hit_token_limit"]) for r in done.values())
    bar = tqdm(total=len(rows), initial=len(done), desc=f"{name} generation", unit="call",
               dynamic_ncols=True, mininterval=1, leave=name != "dev")
    autocast = fp16 and device.type == "cuda"
    with raw_path.open("a", encoding="utf-8") as journal, torch.inference_mode():
        for batch in batches:
            seqs = [prefixes[i] for i in batch]
            width = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), width), pad, dtype=torch.long, device=device)
            mask = torch.zeros((len(seqs), width), dtype=torch.long, device=device)
            for j, seq in enumerate(seqs):
                ids[j, width - len(seq):] = torch.tensor(seq, dtype=torch.long, device=device)
                mask[j, width - len(seq):] = 1
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
                output = model.generate(
                    input_ids=ids, attention_mask=mask, do_sample=False,
                    max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens,
                    eos_token_id=eos, pad_token_id=pad,
                    use_cache=True, num_beams=1, repetition_penalty=1.0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            for j, i in enumerate(batch):
                row = todo[i]
                tokens = output[j, width:].tolist()
                if eos in tokens:
                    tokens = tokens[:tokens.index(eos) + 1]
                hit_limit = eos not in tokens and len(tokens) >= max_new_tokens
                text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
                parse_error = None
                bad = 0
                if fmt == "lines":
                    fixed, bad = from_lines(text, drop_last=hit_limit)
                    parse_error = f"{bad} bad lines" if bad else None
                    status = "lines"
                else:
                    try:
                        if not isinstance(json.loads(text), list):
                            raise ValueError("Expected a JSON array")
                    except (ValueError, TypeError) as exc:
                        parse_error = str(exc)
                    fixed, status = salvage(text) if salvage_json else (text, "off")
                prediction = assemble(calls[row["call_id"]], fixed)
                try:
                    n_parsed = len(json.loads(fixed))
                except (ValueError, TypeError):
                    n_parsed = 0
                record = {"call_id": row["call_id"], "text": text, "generated_token_ids": tokens,
                          "input_tokens": len(seqs[j]), "output_tokens": len(tokens),
                          "generation_seconds": elapsed / len(batch), "batch_size": len(batch),
                          "batch_seconds": elapsed, "parse_error": parse_error,
                          "salvage": status, "discarded_facts": max(0, n_parsed - len(prediction["facts"])),
                          "hit_token_limit": hit_limit, "prediction": prediction,
                          "format": fmt, "bad_lines": bad}
                journal.write(json.dumps(record, ensure_ascii=False) + "\n")
                done[row["call_id"]] = record
                parse_errors += parse_error is not None
                limit_hits += hit_limit
            journal.flush()
            bar.set_postfix(batch=len(batch), sec_per_call=f"{elapsed / len(batch):.2f}",
                            parse_err=parse_errors, limit_hit=limit_hits, refresh=False)
            bar.update(len(batch))
    bar.close()
    model.config.use_cache = cache_flag
    model.train(was_training)
    if set(done) != set(order):
        raise ValueError("Incomplete predictions")
    records = [done[c] for c in order]
    predictions = [r["prediction"] for r in records]
    write_jsonl(out_dir / f"{name}_predictions.jsonl", predictions)
    return predictions, records


def summarize(records):
    """Speed and parsing summary of one generation pass."""
    if not records:
        return {}
    seconds = sorted(r["generation_seconds"] for r in records)
    return {
        "calls": len(records),
        "seconds_per_call_mean": sum(seconds) / len(seconds),
        "seconds_per_call_p50": seconds[len(seconds) // 2],
        "output_tokens_mean": sum(r["output_tokens"] for r in records) / len(records),
        "parse_errors": sum(r["parse_error"] is not None for r in records),
        "salvaged": sum(r.get("salvage") == "salvaged" for r in records),
        "hit_token_limit": sum(bool(r["hit_token_limit"]) for r in records),
        "discarded_facts": sum(r["discarded_facts"] for r in records),
        "note": "seconds are batch time divided by batch size, not single-call latency",
    }
