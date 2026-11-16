"""Recover the complete facts from a model answer whose JSON array is broken.

assemble() returns no facts at all when the whole answer fails to parse, which drops
correct facts written before a truncation or a stray character. salvage() keeps every
fact object that is complete and well formed, and drops only the damaged tail.
Stdlib only, so it can rescore saved predictions anywhere.
"""
import json


def _complete_objects(text):
    """Yield top-level {...} substrings of an array, respecting JSON strings."""
    depth, start, in_string, escaped = 0, None, False, False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                yield text[start:i + 1]
                start = None


def salvage(text):
    """Return (json_array_text, status); status is 'ok', 'salvaged' or 'empty'."""
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return text, "ok"
    except (ValueError, TypeError):
        pass
    facts = []
    for chunk in _complete_objects(text or ""):
        try:
            item = json.loads(chunk)
        except ValueError:
            continue
        if isinstance(item, dict):
            facts.append(item)
    if not facts:
        return "[]", "empty"
    return json.dumps(facts, ensure_ascii=False), "salvaged"
