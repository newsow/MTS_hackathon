"""Training set v3 (data_v3/train_fit.jsonl, 14.11.2026): same calls and facts as v1/v2,
facts re-grounded to the turn that holds the quote, object types fixed, phones masked.

Empty object names (694 facts whose official name is an id such as "u101_00901:ticket0")
become "-": Emil's assembler drops facts with an empty name, while the official metric
matches an empty or punctuation-only name with any gold name. With this replacement the
v3 targets score P=R=1, temporal and state equal to v1 against the official gold.

Dev and val for selection and evaluation stay Emil's files (data_dirty), so v3 runs are
scored on exactly the same inputs as v1/v2 runs.
"""
import hashlib
import json

V3_FIT = "data_v3/train_fit.jsonl"
PLACEHOLDER_NAME = "-"


def fix_target(target):
    facts = json.loads(target)
    for fact in facts:
        if isinstance(fact.get("on"), str) and not fact["on"].strip():
            fact["on"] = PLACEHOLDER_NAME
    return json.dumps(facts, ensure_ascii=False, separators=(",", ":"))


def load_v3(root, data, manifest):
    """Add data["v3"] next to preflight()'s v1/v2 after the same kind of checks."""
    path = root / V3_FIT
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if len(rows) != len(data["v1"]):
        raise ValueError(f"v3 has {len(rows)} rows, expected {len(data['v1'])}")
    if [r["call_id"] for r in rows] != [r["call_id"] for r in data["v1"]]:
        raise ValueError("v3 call order/IDs differ from v1")
    for row, old in zip(rows, data["v1"]):
        if row["weight"] not in (0.3, 1.0):
            raise ValueError(f"Invalid weight in v3 row {row['call_id']}")
        if len(json.loads(row["target"])) != len(json.loads(old["target"])):
            raise ValueError(f"v3 changed the number of facts in {row['call_id']}")
        row["target"] = fix_target(row["target"])
    data["v3"] = rows
    manifest.setdefault("files", {})["v3"] = {"path": V3_FIT, "sha256": hashlib.sha256(raw).hexdigest(),
                                              "empty_object_names_replaced_with": PLACEHOLDER_NAME}
    return rows
