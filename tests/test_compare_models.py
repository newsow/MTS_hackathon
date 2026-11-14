"""Boundary tests for the comparison adapter; scoring is owned by existing modules."""
from copy import deepcopy
import json

import pytest

from src.evaluation import analyze_errors as analyzer
from src.evaluation import compare_models as comparison


def call():
    return {"call_id": "x", "started_at": "2026-03-01T12:00:00", "series": None,
            "turns": [{"idx": 1, "speaker": "client", "text": "Вчера перезагрузила роутер"},
                      {"idx": 4, "speaker": "operator", "text": "Проверим"}], "facts": []}


def item():
    return {"t": 1, "o": "device", "on": "роутер", "a": "action", "v": "перезагрузка",
            "p": 1, "from": "d-1", "to": None}


def write_input(tmp_path, prediction, **kwargs):
    path = tmp_path / "pred.jsonl"
    path.write_text(json.dumps({"call_id": "x", "prediction": prediction, **kwargs}) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("completion", ['{bad', '```json\n[]\n```', '{}', 'null', '"hello"', ''])
def test_malformed_model_response_is_empty_and_logged(tmp_path, completion):
    rows, transport = comparison.preflight(write_input(tmp_path, completion), {"x"})
    pred, _, errors = analyzer.prepare_predictions({r["call_id"]: r for r in rows}, {"x": call()}, "compact")
    assert pred["x"]["facts"] == [] and len(errors) == 1
    assert transport["quarantined_completions"] == []


@pytest.mark.parametrize("completion", ['[NaN]', '[Infinity]', '[-Infinity]', '[1e9999]', '["\\ud800"]', '[' * 1200 + ']' * 1200])
def test_unsafe_completion_quarantined_without_crashing(tmp_path, completion):
    rows, transport = comparison.preflight(write_input(tmp_path, completion), {"x"})
    assert rows[0]["prediction"] == ""
    assert transport["quarantined_completions"][0]["raw_response"] == completion
    pred, _, errors = analyzer.prepare_predictions({"x": rows[0]}, {"x": call()}, "compact")
    assert pred["x"]["facts"] == [] and len(errors) == 1


@pytest.mark.parametrize("change", [{"from": "yesterday"}, {"from": "d0"}, {"from": "wd+:Mon"},
                                   {"from": "2026-02-28"}, {"from": "d+999999999999999"},
                                   {"from": "now", "to": "d-1"}, {"from": None}, {"to": "bad"},
                                   {"t": 999}, {"p": True}])
def test_bad_fact_rejected_without_losing_good_neighbor(tmp_path, change):
    bad = dict(item(), **change)
    rows, _ = comparison.preflight(write_input(tmp_path, analyzer.dumps([bad, item()])), {"x"})
    pred, labels, errors = analyzer.prepare_predictions({"x": rows[0]}, {"x": call()}, "compact")
    assert len(pred["x"]["facts"]) == len(errors) == 1
    assert labels["x", 0]["raw_fact_idx"] == 1
    assert pred["x"]["facts"][0]["valid_from"] == "2026-02-28T12:00:00"


def test_missing_fact_field_and_empty_array(tmp_path):
    bad = item()
    del bad["v"]
    rows, _ = comparison.preflight(write_input(tmp_path, analyzer.dumps([bad])), {"x"})
    pred, _, errors = analyzer.prepare_predictions({"x": rows[0]}, {"x": call()}, "compact")
    assert not pred["x"]["facts"] and len(errors) == 1
    rows, _ = comparison.preflight(write_input(tmp_path, "[]"), {"x"})
    pred, _, errors = analyzer.prepare_predictions({"x": rows[0]}, {"x": call()}, "compact")
    assert not pred["x"]["facts"] and not errors


def test_assembly_uses_turn_and_anchor_but_never_gold_facts(tmp_path):
    rows, _ = comparison.preflight(write_input(tmp_path, analyzer.dumps([item()])), {"x"})
    original = call()
    altered = deepcopy(original)
    altered["facts"] = [{"attribute": "fake", "value": "DO NOT LEAK GOLD"}]
    first = analyzer.prepare_predictions({"x": rows[0]}, {"x": original}, "compact")
    assert first == analyzer.prepare_predictions({"x": rows[0]}, {"x": altered}, "compact")
    assert first[0]["x"]["facts"][0]["speaker"] == "client"


def test_missing_calls_need_explicit_opt_in_and_unknown_always_fails(tmp_path):
    path = write_input(tmp_path, "[]")
    with pytest.raises(ValueError, match="missing 1 Val calls"):
        comparison.preflight(path, {"x", "y"})
    rows, transport = comparison.preflight(path, {"x", "y"}, True)
    assert len(rows) == 1 and transport["missing_call_ids"] == ["y"]
    with pytest.raises(ValueError, match="unknown call_id"):
        comparison.preflight(path, {"z"}, True)


def test_broken_transport_duplicate_and_wrong_contract(tmp_path):
    path = write_input(tmp_path, "[]")
    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match="Duplicate call_id"):
        comparison.preflight(path, {"x"})
    path.write_text("{bad}\n")
    with pytest.raises(ValueError, match=":1:"):
        comparison.preflight(path, {"x"})
    for payload in ([], None, {}):
        with pytest.raises(ValueError, match="must be a string"):
            comparison.preflight(write_input(tmp_path, payload), {"x"})
    with pytest.raises(ValueError, match="full-schema"):
        comparison.preflight(write_input(tmp_path, "[]", facts=[]), {"x"})
    with pytest.raises(ValueError, match="conflicting"):
        comparison.preflight(write_input(tmp_path, "[]", target="[1]"), {"x"})


def test_target_alias_and_input_order_are_supported(tmp_path):
    path = tmp_path / "pred.jsonl"
    analyzer.write_jsonl(path, [{"call_id": "y", "target": "[]"}, {"call_id": "x", "prediction": "[]"}])
    rows, transport = comparison.preflight(path, ["x", "y"])
    assert [r["call_id"] for r in rows] == ["x", "y"]
    assert transport["target_alias_calls"] == 1


def test_nulls_stay_null_and_self_comparison_is_zero():
    metrics = {"n_calls": 383, "fact_recall": 0.25, "grounding_span": None}
    rows = comparison.metric_rows(metrics, metrics, metrics)
    assert [r["v2_minus_v1"] for r in rows] == [0, 0, None]
    rows = comparison.metric_rows(metrics, dict(metrics, fact_recall=0.5), metrics)
    assert rows[1]["v2_minus_v1"] == 0.25


def test_output_never_overwrites_existing_files_or_protected_trees(tmp_path):
    saved = tmp_path / "manual_review.csv"
    saved.write_text("approved")
    with pytest.raises(ValueError, match="new or empty"):
        comparison.ensure_new_output(tmp_path)
    assert saved.read_text() == "approved"
    with pytest.raises(ValueError, match="protected tree"):
        comparison.ensure_new_output(comparison.ROOT / "data/sft_v2/new-output")


def test_pins_original_val_evaluator_and_frozen_modules(monkeypatch):
    hashes = comparison.reference_inputs()
    assert hashes[str(comparison.DATA / "val.jsonl")] == analyzer.sha256(comparison.DATA / "val.jsonl")
    assert comparison.normalized_sha256(comparison.DATA / "val.jsonl") == "fb0dd73bba4b642ca18538751ce4a64d40a569aa7edd1a2a2b595af3c6b6ca83"
    original = comparison.normalized_sha256
    monkeypatch.setattr(comparison, "normalized_sha256", lambda p: "changed" if str(p).endswith("case_metrics.py") else original(p))
    with pytest.raises(ValueError, match="Reference SHA256 mismatch: docs/data/case_metrics.py"):
        comparison.reference_inputs()


def test_reference_hash_tolerates_only_line_endings(tmp_path):
    lf, crlf, changed = [tmp_path / name for name in ("lf.jsonl", "crlf.jsonl", "changed.jsonl")]
    lf.write_bytes(b'{"x":1}\n')
    crlf.write_bytes(b'{"x":1}\r\n')
    changed.write_bytes(b'{"x":2}\n')
    assert comparison.normalized_sha256(lf) == comparison.normalized_sha256(crlf)
    assert comparison.normalized_sha256(lf) != comparison.normalized_sha256(changed)


def test_team_data_directory_is_protected():
    with pytest.raises(ValueError, match="protected tree"):
        comparison.ensure_new_output(comparison.DATA / "reports")


def test_exported_prompt_ignores_gold_and_matches_compact_training_format():
    from src.data.common import prompt_for
    before = call()
    after = deepcopy(before)
    after["facts"] = [{"value": "do not leak"}]
    assert prompt_for(before) == prompt_for(after)
    assert prompt_for(before).startswith("DATE: 2026-03-01")
    assert "[1] C:" in prompt_for(before) and "[4] O:" in prompt_for(before)
