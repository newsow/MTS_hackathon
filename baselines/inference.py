"""Shared label-free, batch=1 generation with whole-turn windows."""
from __future__ import annotations
import time
from collections import Counter
from .codec import decode, fact_key
from .common import public_call
from .prompts import prompt_ids


def windows(call, tokenizer, config, context_limit=None):
    c = public_call(call)
    context = min(config["max_length"], context_limit or config["max_length"])
    budget = context - config["max_new_tokens"]
    if budget <= 0:
        raise ValueError("max_new_tokens must be less than context length")
    mode = config["prompt_mode"]
    if len(prompt_ids(tokenizer, c, mode)) <= budget:
        return [c]
    turns, start, chunks = c["turns"], 0, []
    if not turns:
        raise ValueError("Prompt alone exceeds context budget")
    while start < len(turns):
        end, best = start + 1, None
        while end <= len(turns):
            part = {**c, "turns": turns[start:end]}
            if len(prompt_ids(tokenizer, part, mode)) > budget:
                break
            best = part
            end += 1
        if best is None:
            raise ValueError(f"{c['call_id']}: one whole turn ({turns[start]['idx']}) cannot fit context")
        chunks.append(best)
        count = len(best["turns"])
        if start + count == len(turns):
            break
        overlap = min(max(0, config.get("overlap_turns", 2)), count - 1)
        start += count - overlap
    return chunks


def merge_chunks(predictions, call_id):
    # Preserve distinct same-name objects within a window using occurrence index.
    # Across windows, match (type, name, occurrence). Ambiguous repeated names are a limitation.
    ids, facts, seen = {}, [], Counter()
    for prediction in predictions:
        local, counts, chunk_counts = {}, Counter(), Counter()
        for f in prediction["facts"]:
            obj = f["object"]
            if obj["id"] not in local:
                pair = (obj["type"], obj["name"])
                identity = (*pair, counts[pair])
                counts[pair] += 1
                local[obj["id"]] = ids.setdefault(identity, f"{call_id}:obj{len(ids)}")
            f = {**f, "object": {**obj, "id": local[obj["id"]]}}
            key = (f["object"]["id"], *fact_key(f))
            chunk_counts[key] += 1
            # Remove repetitions caused by overlapping windows, retain within-window multiplicity.
            if chunk_counts[key] > seen[key]:
                facts.append(f)
        seen |= chunk_counts
    return {"call_id": call_id, "facts": facts}


def predict_call(model, tokenizer, call, config):
    import torch
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    was_training, old_cache = model.training, model.config.use_cache
    model.eval()
    model.config.use_cache = True
    raw, predictions, diagnostics = [], [], []
    n_input, n_output = 0, 0
    try:
        chunks = windows(call, tokenizer, config, getattr(model.config, "max_position_embeddings", None))
        with torch.inference_mode():
            for part in chunks:
                ids = prompt_ids(tokenizer, part, config["prompt_mode"])
                tokens = torch.tensor([ids], dtype=torch.long, device=device)
                output = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                    max_new_tokens=config["max_new_tokens"], do_sample=False, num_beams=1,
                    temperature=None, top_p=None, top_k=None, use_cache=True,
                    eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
                generated = output[0, len(ids):].tolist()
                text = tokenizer.decode(generated, skip_special_tokens=True)
                pred, diag = decode(text, part)
                diag["hit_token_limit"] = len(generated) >= config["max_new_tokens"]
                diag["turn_indices"] = [t["idx"] for t in part["turns"]]
                predictions.append(pred)
                diagnostics.append(diag)
                raw.append(text)
                n_input += len(ids)
                n_output += len(generated)
    finally:
        model.config.use_cache = old_cache
        model.train(was_training)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return merge_chunks(predictions, call["call_id"]), {
        "call_id": call["call_id"], "seconds": elapsed, "windows": diagnostics, "raw": raw,
        "input_tokens": n_input, "generated_tokens": n_output}
