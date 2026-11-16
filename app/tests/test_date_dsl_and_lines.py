"""The learned date DSL is compiled by code in both output formats."""
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.service.backend import Generation
from app.service.config import Settings
from app.service.engine import postprocess
from app.service.main import create_app
from app.service.rules import extract_rules
from app.service.vendor.dates import label_to_date
from app.service.vendor.lines import from_lines, to_lines

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("anchor,label,expected", [
    ("2026-11-13T10:30:00+03:00", "d-1", "2026-11-12T10:30:00+03:00"),
    ("2026-11-13T10:30:00", "now", "2026-11-13T10:30:00"),
    ("2026-11-13T10:30:00", "d+3", "2026-11-16T10:30:00"),
    ("2026-01-01T00:00:00Z", "d-1", "2025-12-31T00:00:00+00:00"),
    ("2028-03-01T12:00:00", "d-1", "2028-02-29T12:00:00"),
    ("2026-03-01T12:00:00", "d-1", "2026-02-28T12:00:00"),
    ("2026-03-31T12:00:00", "m-1", "2026-02-28T12:00:00"),
    ("2028-03-31T12:00:00", "m-1", "2028-02-29T12:00:00"),
    ("2026-01-31T12:00:00", "m-1", "2025-12-31T12:00:00"),
    ("2026-11-13T12:00:00", "wd-:вт", "2026-11-10T12:00:00"),
    ("2026-11-13T12:00:00", "wd+:вт", "2026-11-17T12:00:00"),
    ("2026-11-13T12:00:00", "wd-:пт", "2026-11-06T12:00:00"),
    ("2026-11-13T12:00:00", "wd+:пт", "2026-11-20T12:00:00"),
    ("2026-11-13T12:00:00", "w-1", "2026-11-06T12:00:00"),
    ("2026-11-13T12:00:00", "far", "2026-03-23T12:00:00"),
])
def test_date_dsl(anchor, label, expected):
    assert label_to_date(label, anchor) == expected


@pytest.mark.parametrize("label", ["", "d-0", "d+0", "d1", "d--1", "wd-:xx", "2026-11-12", "yesterday", None])
def test_dsl_does_not_accept_guessed_iso_or_unknown_labels(label):
    with pytest.raises(ValueError):
        label_to_date(label, "2026-11-13T12:00:00")


def source():
    return {"call_id": "dsl:1", "started_at": "2026-11-13T12:00:00+03:00",
            "turns": [{"idx": 7, "speaker": "client", "text": "Вчера перестал работать роутер."}]}


def compact():
    return {"t": 7, "o": "device", "on": "роутер", "a": "service_state",
            "v": "полностью не работает", "p": 1, "from": "d-1", "to": None}


@pytest.mark.parametrize("fmt", ["json", "lines"])
def test_dsl_through_actual_endpoint_assembly_with_controlled_model_output(fmt):
    class Backend:
        device = "test"

        def load(self):
            pass

        def generate(self, call):
            assert "facts" not in call
            text = json.dumps([compact()], ensure_ascii=False)
            return Generation(to_lines(text) if fmt == "lines" else text)

    with TestClient(create_app(Settings(response_format=fmt, hybrid=False), Backend())) as client:
        response = client.post("/v1/extract/debug?include_model_output=true", json=source())
        assert response.status_code == 200
        data = response.json()
        assert "d-1" in data["meta"]["raw_model_output"]
        fact = data["prediction"]["facts"][0]
        assert fact["valid_from"] == "2026-11-12T12:00:00+03:00"
        assert fact["valid_to"] is None
        assert fact["speaker"] == "client"
        assert fact["source"]["turn_idx"] == 7
        assert "raw_model_output" not in client.post("/v1/extract/debug", json=source()).json()["meta"]


@pytest.mark.skipif(not all((ROOT / f"data_v3/{s}.jsonl").is_file() for s in ["train_fit", "train_dev", "val"]), reason="External SFT corpus not installed")
def test_all_v3_targets_roundtrip_without_losing_fields():
    for name in ["train_fit", "train_dev", "val"]:
        with (ROOT / f"data_v3/{name}.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                text, errors = from_lines(to_lines(row["target"]))
                assert errors == 0, row["call_id"]
                assert json.loads(text) == json.loads(row["target"]), row["call_id"]


@pytest.mark.parametrize("bad_value", ["two|fields", "two\nlines", " leading", "trailing ", "two\u2028lines"])
def test_encoder_refuses_unrepresentable_fields(bad_value):
    with pytest.raises(ValueError):
        to_lines(json.dumps([{**compact(), "v": bad_value}]))


def test_broken_lines_do_not_destroy_good_facts():
    good = to_lines(json.dumps([compact()]))
    text, errors = from_lines("junk\n" + good + "\n7|device|роутер|service_state|x|bad|now|")
    assert errors == 2
    assert json.loads(text) == [compact()]


@pytest.mark.parametrize("start,end", [("now", "d-1"), ("2026-11-12", None), ("d+999999999", None)])
def test_bad_date_intervals_dropped_without_server_error(start, end):
    result, meta = postprocess(source(), Generation(json.dumps([{**compact(), "from": start, "to": end}])), hybrid=False)
    assert result["facts"] == []
    assert "invalid_facts_dropped" in meta["warnings"]


def test_unavailable_and_runtime_failure_routes():
    class Broken:
        def load(self):
            raise RuntimeError("simulated missing weights")

    with TestClient(create_app(Settings(), Broken())) as client:
        for path in ["/extract", "/v1/extract", "/v1/extract/debug", "/v1/extract/batch"]:
            assert client.post(path, json={"calls": [source()]} if path.endswith("batch") else source()).status_code == 503
        assert client.get("/readyz").status_code == 503
        assert client.get("/healthz").status_code == 200


@pytest.mark.parametrize("anchor,expected", [
    ("2026-11-13T12:00:00+03:00", "2026-11-12T00:00:00+03:00"),
    ("2026-12-01T12:00:00+03:00", "2026-11-30T00:00:00+03:00"),
    ("2028-03-01T12:00:00+03:00", "2028-02-29T00:00:00+03:00"),
])
def test_user_yesterday_router_example_is_extracted_even_if_model_returns_empty(anchor, expected):
    call = source()
    call["started_at"] = anchor
    facts = extract_rules(call)
    assert len(facts) == 1
    assert facts[0]["value"] == "полностью не работает"
    assert facts[0]["valid_from"] == expected
    for text in ["Вчера роутер не перестал работать.", "Вчера перестал работать роутер?",
                 "Если вчера перестал работать роутер, что делать?", "У соседа вчера перестал работать роутер."]:
        call["turns"][0]["text"] = text
        assert extract_rules(call) == []


def test_runtime_failure_does_not_leave_inference_locked():
    class RuntimeBroken:
        def load(self):
            pass

        def generate(self, call):
            raise RuntimeError("simulated inference failure")

    api = create_app(Settings(), RuntimeBroken())
    with TestClient(api) as client:
        assert client.post("/v1/extract", json=source()).status_code == 500
        assert not api.state.engine.lock.locked()
        assert client.get("/healthz").status_code == 200
