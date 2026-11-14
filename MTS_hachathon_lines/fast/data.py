"""One shared prompt/encoding path for both training and inference."""
from fast.lines import SYSTEM_LINES
from training.data import SYSTEM


def system_for(fmt):
    if fmt == "json":
        return SYSTEM
    if fmt == "lines":
        return SYSTEM_LINES
    raise ValueError(f"Unknown response format: {fmt}")


def prefix_ids(tokenizer, prompt, system):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False)


def encode(tokenizer, row, system):
    prefix = prefix_ids(tokenizer, row["prompt"], system)
    target = tokenizer.encode(row["target"], add_special_tokens=False) + [tokenizer.eos_token_id]
    return {"call_id": row["call_id"], "input_ids": prefix + target,
            "labels": [-100] * len(prefix) + target, "response_start": len(prefix),
            "weight": row["weight"]}
