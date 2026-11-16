import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.service.backend import Generation, InputTooLong, build_prompt
from app.service.config import Settings
from app.service.engine import postprocess
from app.service.main import create_app
from app.service.rules import explicit_date, extract_rules

ROOT = Path(__file__).resolve().parents[2]
ANCHOR = "2026-11-15T12:00:00+03:00"  # Sunday


def call(text, speaker="client"):
    return {"call_id": "test:1", "started_at": ANCHOR,
            "turns": [{"idx": 4, "speaker": speaker, "text": text}]}


def compact(**updates):
    return {"t": 4, "o": "service", "on": "домашний интернет", "a": "service_state",
            "v": "работает нормально", "p": 1, "from": "now", "to": None, **updates}


class FakeBackend:
    device = "cpu"

    def load(self):
        pass

    def generate(self, data):
        assert "facts" not in data
        return Generation(json.dumps([compact()]))


@pytest.mark.parametrize("text", [
    "У меня домашний интернет не работает?",
    "Если домашний интернет не работает, что делать",
    "У соседа домашний интернет не работает.",
    "Кажется, домашний интернет не работает.",
    "Мне сказали, что домашний интернет не работает.",
    "Домашний интернет не работает нормально.",
    "Я не перезагрузил роутер.",
    "Я хочу перезагрузить роутер.",
    "Не я перезагрузил роутер.",
    "Он перезагрузил роутер.",
    "Заявка 12345 не выполнена.",
    "У меня тариф не Базовый.",
    "Можем предложить тариф Базовый.",
])
def test_traps_are_not_rule_facts(text):
    assert extract_rules(call(text)) == []


@pytest.mark.parametrize("text,expected", [
    ("позавчера", "2026-11-13"), ("вчера", "2026-11-14"),
    ("сегодня", "2026-11-15"), ("послезавтра", "2026-11-17"),
    ("через три дня", "2026-11-18"), ("два дня назад", "2026-11-13"),
    ("через две недели", "2026-11-29"), ("со вторника", "2026-11-10"),
    ("месяц назад", "2026-10-15"), ("2026-10-01", "2026-10-01"),
])
def test_dates(text, expected):
    assert explicit_date(text, ANCHOR) == expected + "T00:00:00+03:00"


def test_ambiguous_date_and_month_end():
    assert explicit_date("вчера и сегодня", ANCHOR) is None
    assert explicit_date("месяц назад", "2026-03-31T12:00:00") == "2026-02-28T00:00:00"
    assert explicit_date("завтра после двух дня", ANCHOR) == "2026-11-16T14:00:00+03:00"


def test_rule_grounding_and_polarity():
    source = call("Вчера домашний интернет полностью не работает.")
    facts = extract_rules(source)
    assert len(facts) == 1
    assert facts[0]["polarity"] == 1  # Symptom negation is not a negated fact.
    assert facts[0]["valid_from"].startswith("2026-11-14")
    a, b = facts[0]["source"]["span"]
    assert source["turns"][0]["text"][a:b] == facts[0]["source"]["quote"]
    assert extract_rules(call("Домашний интернет больше не использую."))[0]["polarity"] == -1


def test_multiple_objects_not_assigned_arbitrarily():
    assert extract_rules(call("Домашний интернет и мобильный интернет не работает.")) == []


def test_tariff_longest_and_plus():
    assert extract_rules(call("У меня тариф Анлим+."))[0]["value"] == "Анлим+"
    assert extract_rules(call("У меня тариф Новый базовый."))[0]["value"] == "Новый базовый"


def test_state_transitions():
    source = call("Вчера домашний интернет не работает.")
    source["turns"].append({"idx": 8, "speaker": "client", "text": "Сегодня домашний интернет работает нормально."})
    first, second = extract_rules(source)
    assert first["valid_to"] == second["valid_from"]
    assert second["valid_to"] is None


def test_agreement_requires_confirmation():
    source = call("Оформляю выезд специалиста на завтра.", "operator")
    assert extract_rules(source) == []
    source["turns"].append({"idx": 5, "speaker": "client", "text": "Да, подходит."})
    fact = extract_rules(source)[0]
    assert fact["attribute"] == "agreement"
    assert fact["valid_from"].startswith("2026-11-16")
    source["turns"][1]["text"] = "Нет, не подходит."
    assert extract_rules(source) == []


@pytest.mark.skipif(not (ROOT / "data_v3/train_fit.jsonl").is_file(), reason="External SFT corpus not installed")
def test_prompt_matches_training():
    row = json.loads((ROOT / "data_v3/train_fit.jsonl").open().readline())
    import re
    turns = [{"idx": int(m[1]), "speaker": "operator" if m[2] == "O" else "client", "text": m[3]}
             for m in re.finditer(r"^\[(\d+)\] ([OC]): (.*?)(?=^\[\d+\] [OC]: |\Z)", row["prompt"], re.M | re.S)]
    for turn in turns:
        turn["text"] = turn["text"].rstrip("\n")
    assert build_prompt({"started_at": row["prompt"][6:16] + "T00:00:00", "turns": turns}) == row["prompt"]
    from app.service.vendor.prompt import SYSTEM
    from training.data import SYSTEM as TRAIN_SYSTEM
    assert SYSTEM == TRAIN_SYSTEM


def test_salvage_and_invalid_facts():
    raw = '[' + json.dumps(compact()) + ', {"t":'
    result, meta = postprocess(call("Домашний интернет работает нормально."), Generation(raw, truncated=True))
    assert len(result["facts"]) == 1
    assert "json_salvaged" in meta["warnings"]
    assert "generation_truncated" in meta["warnings"]
    invalid = [compact(t=999), compact(p=True), compact(**{"from": "bad"})]
    assert postprocess(call("Здравствуйте"), Generation(json.dumps(invalid)))[0]["facts"] == []


def test_lines_truncated_tail():
    raw = "4|service|домашний интернет|service_state|работает нормально|1|now|\n4|client|-|action|unfinished|1|now|"
    result, meta = postprocess(call("Здравствуйте"), Generation(raw, truncated=True), "lines", False)
    assert len(result["facts"]) == 1
    assert "generation_truncated" in meta["warnings"]


def test_model_dates_and_identity_preserved():
    source = call("Домашний интернет работает нормально.")
    result, _ = postprocess(source, Generation(json.dumps([compact(**{"from": "far"})])))
    assert len(result["facts"]) == 1
    assert result["facts"][0]["valid_from"] != ANCHOR
    assert result["facts"][0]["source"]["quote"] == source["turns"][0]["text"]


def test_api_rules_and_schema():
    with TestClient(create_app(Settings(backend="rules"))) as client:
        assert client.get("/", follow_redirects=False).headers["location"] == "/docs"
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").json()["backend"] == "rules"
        payload = json.loads((ROOT / "app/examples/call.json").read_text())
        payload["facts"] = [{"secret": "must never influence prediction"}]
        response = client.post("/extract", json=payload)
        assert response.status_code == 200
        assert len(response.json()["facts"]) == 3
        assert "rules_only_no_model" in response.headers["X-Extraction-Warnings"]
        a = client.post("/v1/extract/debug", json=payload).json()
        assert a["meta"]["rule_facts"] == 3
        assert client.get("/metrics").json()["calls"] == 2
        assert client.get("/openapi.json").status_code == 200


def test_api_ignores_gold_and_returns_official_shape():
    with TestClient(create_app(Settings(hybrid=False), FakeBackend())) as client:
        source = call("Здравствуйте")
        source["facts"] = [{"value": "CANARY"}]
        response = client.post("/v1/extract", json=source)
        assert response.status_code == 200
        assert "CANARY" not in response.text
        assert response.json()["facts"][0]["speaker"] == "client"
        assert "meta" not in response.json()


@pytest.mark.parametrize("change", [
    {"started_at": "bad"}, {"started_at": "2026-11-15"}, {"turns": []},
    {"turns": [{"idx": True, "speaker": "client", "text": "x"}]},
    {"turns": [{"idx": 1, "speaker": "client", "text": "x"}] * 2},
    {"turns": [{"idx": 1, "speaker": "system", "text": "x"}]},
])
def test_api_input_validation(change):
    with TestClient(create_app(Settings(backend="rules"))) as client:
        assert client.post("/extract", json={**call("Привет"), **change}).status_code == 422


def test_batch_limits_and_busy():
    api = create_app(Settings(backend="rules"))
    with TestClient(api) as client:
        source = call("Привет")
        assert client.post("/v1/extract/batch", json={"calls": [source]}).status_code == 200
        assert client.post("/v1/extract/batch", json={"calls": [source] * 2}).status_code == 422
        api.state.engine.lock.acquire()
        try:
            assert client.get("/healthz").status_code == 200
            assert client.post("/extract", json=source).status_code == 429
        finally:
            api.state.engine.lock.release()
        assert client.post("/extract", content=b" " * 2_000_001).status_code == 413


def test_failed_model_does_not_silently_fall_back():
    class Broken(FakeBackend):
        def load(self):
            raise RuntimeError("missing weights")
    with TestClient(create_app(Settings(), Broken())) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503
        assert client.post("/extract", json=call("Привет")).status_code == 503


def test_token_limit_returns_422_and_releases_lock():
    class Long(FakeBackend):
        def generate(self, data):
            raise InputTooLong("too long")
    api = create_app(Settings(), Long())
    with TestClient(api) as client:
        assert client.post("/extract", json=call("Привет")).status_code == 422
        assert not api.state.engine.lock.locked()


@pytest.mark.skipif(not all((ROOT / p).is_file() for p in ["docs/data/train.jsonl", "docs/data/val.jsonl"]), reason="External official corpus not installed")
def test_official_corpora_fit_input_contract():
    from app.service.schemas import Call
    for path in [ROOT / "docs/data/val.jsonl", ROOT / "docs/data/train.jsonl"]:
        with path.open() as stream:
            for line in stream:
                assert "facts" not in Call.model_validate_json(line).model_dump()
