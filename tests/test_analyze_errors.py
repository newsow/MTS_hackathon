"""Independent edge cases for the evaluator wrapper and diagnostic accounting."""
from copy import deepcopy
import json

import pytest

from src.evaluation.analyze_errors import (DATA, analyze, check_schema_predictions, date_groups, load_calls,
                                           official_module, prepare_predictions, top_errors)


def fact(value="нет сети", attr="service_state", turn=1):
    return {"object": {"id": "x:dev0", "type": "device", "name": "роутер"}, "attribute": attr,
            "value": value, "polarity": 1, "valid_from": "2026-05-19T00:00:00", "valid_to": None,
            "speaker": "client", "source": {"turn_idx": turn, "quote": None, "span": None}}


def call(facts=None):
    return {"call_id": "x", "started_at": "2026-05-19T12:00:00", "series": None,
            "turns": [{"idx": 1, "speaker": "client", "text": "Сегодня нет сети"},
                      {"idx": 3, "speaker": "operator", "text": "Проверим"}],
            "facts": facts if facts is not None else [fact()]}


@pytest.fixture
def evaluator():
    return official_module(DATA / "case_metrics.py")


def test_missing_call_is_fn_and_extra_call_ignored_officially(evaluator):
    gold = {"x": call()}
    result = analyze(gold, {"unknown": {"facts": [fact()]}}, evaluator)
    assert result["metrics"]["n_pred_facts"] == 0
    assert result["by_attribute"][2]["attribute"] == "service_state"
    assert sum(r["fn"] for r in result["by_attribute"]) == 1
    assert sum(r["fp"] for r in result["by_attribute"]) == 0
    assert result["errors"][0]["gold_source_text"] == "Сегодня нет сети"


def test_duplicate_equal_facts_counted_by_identity(evaluator):
    a, b = fact(), fact()
    result = analyze({"x": call([a, b])}, {"x": {"facts": [fact()]}}, evaluator)
    assert result["metrics"]["fact_recall"] == 0.5
    assert sum(r["fn"] for r in result["by_attribute"]) == 1
    result = analyze({"x": call()}, {"x": {"facts": [a, b]}}, evaluator)
    assert result["metrics"]["fact_precision"] == 0.5
    assert sum(r["fp"] for r in result["by_attribute"]) == 1


def test_date_and_source_errors_keep_matching_and_signed_delta(evaluator):
    p = fact(turn=3)
    p["valid_from"] = "2026-05-20T12:00:00"
    result = analyze({"x": call()}, {"x": {"facts": [p]}}, evaluator)
    assert result["metrics"]["fact_precision"] == 1
    assert result["metrics"]["temporal_recall"] == 0
    assert result["metrics"]["grounding_turn"] == 0
    row = next(r for r in result["errors"] if r["error_type"] == "date")
    assert row["delta_days"] == 1 and row["gold_label"] == "now"
    assert row["pred_source_text"] == "Проверим"
    assert any(r["group"] == "now" and r["errors"] == 1 for r in date_groups(result["date_rows"]))


def test_nullable_end_error_is_not_zero_day_error(evaluator):
    p = fact()
    p["valid_to"] = "2026-05-20T00:00:00"
    result = analyze({"x": call()}, {"x": {"facts": [p]}}, evaluator)
    row = next(r for r in result["errors"] if r["error_type"] == "date")
    assert row["field"] == "valid_to" and row["delta_days"] is None
    assert row["gold_label"] is None


def test_object_blind_state_failure_visible_even_gold_self(evaluator):
    first = fact("нет сети")
    second = fact("работает нормально")
    second["object"] = {"id": "x:dev1", "type": "device", "name": "телевизор"}
    source = call([first, second])
    result = analyze({"x": source}, {"x": deepcopy(source)}, evaluator)
    assert result["metrics"]["state_accuracy"] == 0.5
    assert sum(s["object_name_filtered_correct"] for s in result["states"]) == 2
    row = next(r for r in result["errors"] if r["error_type"] == "state")
    assert "official_ignores_multiple_objects" in row["reason"]


def test_compact_rejections_logged_and_labels_preserved():
    good = {"t": 1, "o": "device", "on": "роутер", "a": "service_state", "v": "нет сети", "p": 1, "from": "now", "to": None}
    raw = {"x": {"call_id": "x", "prediction": json.dumps([None, good, dict(good, t=999)])}}
    preds, labels, rejected = prepare_predictions(raw, {"x": call()})
    assert len(preds["x"]["facts"]) == 1
    assert labels["x", 0]["raw_fact_idx"] == 1
    assert labels["x", 0]["from"] == "now"
    assert len(rejected) == 2
    preds, _, rejected = prepare_predictions({"x": {"call_id": "x", "prediction": "{bad"}}, {"x": call()})
    assert preds["x"]["facts"] == [] and len(rejected) == 1


def test_input_errors_are_explicit(tmp_path):
    p = tmp_path / "duplicate.jsonl"
    p.write_text('{"call_id":"x"}\n{"call_id":"x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate call_id"):
        load_calls(p)
    p.write_text('{bad}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=":1:"):
        load_calls(p)
    f = fact()
    f["source"]["turn_idx"] = []
    with pytest.raises(ValueError, match="turn_idx"):
        check_schema_predictions({"x": {"facts": [f]}})


def test_review_diversity_and_limit():
    rows = [{"error_type": kind, "priority": 50 + i, "call_id": str(i), "gold_fact_idx": i, "pred_fact_idx": i}
            for i in range(40) for kind in ("false_positive", "false_negative", "date", "state", "source")]
    selected = top_errors(rows)
    assert len(selected) == 30
    assert len({(r["call_id"], r["gold_fact_idx"], r["pred_fact_idx"]) for r in selected}) == 30
    assert {r["error_type"] for r in selected} == {"false_positive", "false_negative", "date", "state", "source"}
