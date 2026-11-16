"""Reproducible real HTTP audit: train calls, latency, routes, DSL and R4 replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import random
import statistics
import time

import httpx

from service.backend import Generation, build_prompt
from service.engine import postprocess
from service.schemas import Prediction
from service.vendor.assemble import assemble
from service.vendor.dates import label_to_date
from service.vendor.lines import from_lines, to_lines
from service.vendor.salvage import salvage

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def choose_calls(count=8):
    train = [json.loads(line) for line in (ROOT / "docs/data/train.jsonl").read_text().splitlines()]
    fit_ids = {json.loads(line)["call_id"] for line in (ROOT / "data_v3/train_fit.jsonl").read_text().splitlines()}
    eligible = [c for c in train if c["call_id"] in fit_ids]
    eligible.sort(key=lambda c: (len(build_prompt(c)), c["call_id"]))
    rng = random.Random(16112026)
    selected = []
    for i in range(4):
        bucket = eligible[len(eligible)*i//4:len(eligible)*(i+1)//4]
        selected.extend(rng.sample(bucket, count//4))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    out = args.output
    spec = importlib.util.spec_from_file_location("official", ROOT / "docs/data/case_metrics.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    checks, requests, cases = [], [], []

    def check(name, condition, detail=None):
        checks.append({"name": name, "passed": bool(condition), "detail": detail})
        save(out / "checks.json", checks)
        if not condition:
            print("FAIL", name, detail, flush=True)

    client = httpx.Client(base_url=args.url, timeout=600, trust_env=False)

    def request(method, path, expected=200, **kwargs):
        started = time.perf_counter()
        response = client.request(method, path, **kwargs)
        elapsed = time.perf_counter() - started
        requests.append({"method": method, "path": path, "status": response.status_code,
                         "expected": expected, "wall_seconds": elapsed})
        check(f"{method} {path}: {expected}", response.status_code == expected,
              response.text[:500] if response.status_code != expected else None)
        jsonl(out / "requests.jsonl", requests)
        return response, elapsed

    ready, _ = request("GET", "/readyz")
    check("real CPU model loaded", ready.json().get("backend") == "transformers" and ready.json().get("ready"))
    save(out / "ready.json", ready.json())
    initial, _ = request("GET", "/metrics")
    save(out / "metrics-before.json", initial.json())
    for path in ["/healthz", "/docs", "/redoc", "/docs/oauth2-redirect", "/openapi.json"]:
        response, _ = request("GET", path)
        if path == "/openapi.json":
            save(out / "openapi.json", response.json())
    response, _ = request("GET", "/", expected=307)
    check("root redirects to docs", response.headers.get("location") == "/docs")
    request("GET", "/missing-route", expected=404)
    request("GET", "/v1/extract", expected=405)

    minimal = {"call_id": "audit:warmup", "started_at": "2026-11-13T12:00:00",
               "turns": [{"idx": 0, "speaker": "client", "text": "Здравствуйте."}]}
    # Warmup, route aliases and gold isolation are separate from measured train calls.
    first, _ = request("POST", "/extract", json=minimal)
    check("official response schema", bool(Prediction.model_validate(first.json())))
    second, _ = request("POST", "/v1/extract", json={**minimal, "facts": [{"value": "GOLD_CANARY_IGNORE"}]})
    check("aliases agree; gold has no effect", first.json() == second.json())
    debug, _ = request("POST", "/v1/extract/debug", json=minimal)
    check("raw output remains opt-in", "raw_model_output" not in debug.json()["meta"])
    for label, payload in [
        ("missing fields", {}), ("invalid date", {**minimal, "started_at": "not-a-date"}),
        ("date without time", {**minimal, "started_at": "2026-11-13"}),
        ("empty turns", {**minimal, "turns": []}),
        ("duplicate idx", {**minimal, "turns": minimal["turns"] * 2}),
        ("invalid speaker", {**minimal, "turns": [{"idx": 0, "speaker": "system", "text": "x"}]}),
        ("boolean idx", {**minimal, "turns": [{"idx": True, "speaker": "client", "text": "x"}]}),
    ]:
        response, _ = request("POST", "/v1/extract", expected=422, json=payload)
        check(label, response.status_code == 422)
    request("POST", "/v1/extract", expected=422, content=b"{", headers={"Content-Type": "application/json"})
    request("POST", "/v1/extract", expected=413, content=b" " * 2_000_001)
    request("POST", "/v1/extract", expected=413,
            content=iter([b" " * 500_001] * 4))  # chunked body, no Content-Length
    request("POST", "/v1/extract/batch", expected=422, json={"calls": []})
    request("POST", "/v1/extract/batch", expected=422, json={"calls": [minimal] * 2})
    request("POST", "/v1/extract/batch", expected=422,
            json={"calls": [{**minimal, "call_id": str(i)} for i in range(17)]})
    long_call = {**minimal, "turns": [{"idx": i, "speaker": "client", "text": "тест " * 4000} for i in range(4)]}
    response, _ = request("POST", "/v1/extract", expected=422, json=long_call)
    check("token overflow rejected without truncation", "tokens" in response.text and "limit" in response.text)

    selected = choose_calls()
    gold = {c["call_id"]: c for c in selected}
    safe = [{k: v for k, v in c.items() if k != "facts"} for c in selected]
    jsonl(out / "gold.jsonl", selected)
    jsonl(out / "inputs.jsonl", safe)
    save(out / "selection.json", {"seed": 16112026, "count": 8,
         "method": "2 calls uniformly sampled within each of 4 prompt character-length quartiles; training-fit IDs only",
         "call_ids": list(gold), "attributes": sorted({f["attribute"] for c in selected for f in c["facts"]}),
         "prompt_characters": [len(build_prompt(c)) for c in selected],
         "train_sha256": hashlib.sha256((ROOT / "docs/data/train.jsonl").read_bytes()).hexdigest(),
         "metrics_sha256": hashlib.sha256((ROOT / "docs/data/case_metrics.py").read_bytes()).hexdigest()})
    predictions, model_predictions = {}, {}
    for index, call in enumerate(safe):
        print(f"TRAIN {index+1}/8 {call['call_id']} chars={len(build_prompt(call))}", flush=True)
        if index == 0:
            # Observe the real inference lock and probe health while CPU inference runs.
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(request, "POST", "/v1/extract/debug?include_model_output=true", json=call)
                time.sleep(0.5)
                health, health_time = request("GET", "/healthz")
                check("health stays responsive during inference", health_time < 5, {"seconds": health_time})
                busy, _ = request("POST", "/v1/extract", expected=429, json=minimal)
                check("busy response carries Retry-After", busy.headers.get("Retry-After") == "2")
                response, wall = future.result()
        else:
            response, wall = request("POST", "/v1/extract/debug?include_model_output=true", json=call)
        if response.status_code != 200:
            raise RuntimeError(f"Cannot score failed train request: {response.status_code}")
        record = response.json()
        prediction, meta = record["prediction"], record["meta"]
        Prediction.model_validate(prediction)
        check(f"{call['call_id']}: unchanged transcript", prediction["turns"] == call["turns"])
        predictions[call["call_id"]] = prediction
        fixed, _ = salvage(meta["raw_model_output"])
        compact = json.loads(fixed)
        model = assemble(call, fixed)
        model_predictions[call["call_id"]] = model
        lines = to_lines(fixed)
        recovered, bad = from_lines(lines)
        check(f"{call['call_id']}: R4 roundtrip", bad == 0 and json.loads(recovered) == compact)
        reconstructed, _ = postprocess(call, Generation(lines), response_format="lines")
        check(f"{call['call_id']}: JSON/lines same official output",
              json.loads(json.dumps(reconstructed)) == prediction)
        date_trace = []
        for fact in compact:
            for endpoint in ("from", "to"):
                value = fact[endpoint]
                if value is not None:
                    converted = label_to_date(value, call["started_at"])
                    date_trace.append({"turn_idx": fact["t"], "attribute": fact["a"],
                                       "value": fact["v"], "endpoint": endpoint,
                                       "label": value, "iso": converted})
        for fact in prediction["facts"]:
            source = fact["source"]
            turns = {t["idx"]: t for t in call["turns"]}
            check(f"{call['call_id']}: speaker/turn", fact["speaker"] == turns[source["turn_idx"]]["speaker"])
            if source["span"] is not None:
                a, b = source["span"]
                check(f"{call['call_id']}: exact quote", source["quote"] == turns[source["turn_idx"]]["text"][a:b])
        matches = official.match_facts(gold[call["call_id"]]["facts"], prediction["facts"])
        matched_gold = {id(g) for g, _, _ in matches}
        matched_pred = {id(p) for _, p, _ in matches}
        details = {"matches": [{"gold": g, "prediction": p,
                                "dates_correct_by_day": all((g.get(k) or "")[:10] == (p.get(k) or "")[:10]
                                                            for k in ["valid_from", "valid_to"])} for g, p, _ in matches],
                   "missed_gold": [g for g in gold[call["call_id"]]["facts"] if id(g) not in matched_gold],
                   "unmatched_predictions": [p for p in prediction["facts"] if id(p) not in matched_pred]}
        case = {"call_id": call["call_id"], "wall_seconds": wall, "meta": meta,
                "score": official.evaluate({call["call_id"]: gold[call["call_id"]]}, {call["call_id"]: prediction}),
                "date_trace": date_trace, "lines": lines, "comparison": details}
        cases.append(case)
        save(out / f"case-{index+1:02d}.json", case)
        jsonl(out / "predictions.jsonl", predictions.values())
        jsonl(out / "model-predictions.jsonl", model_predictions.values())
        print(f"DONE {index+1}/8 wall={wall:.2f}s tokens={meta['output_tokens']} "
              f"P={case['score']['fact_precision']} R={case['score']['fact_recall']}", flush=True)

    print("BATCH: replay first two train calls through HTTP", flush=True)
    batch, batch_time = request("POST", "/v1/extract/batch", json={"calls": safe[:2]})
    save(out / "batch.json", {"wall_seconds": batch_time, **batch.json()})
    check("batch preserves order", [p["call_id"] for p in batch.json()["predictions"]] == [c["call_id"] for c in safe[:2]])
    check("batch agrees with single call", batch.json()["predictions"] == [predictions[c["call_id"]] for c in safe[:2]])

    probes = []
    for day, expected_day in [("2026-11-13", "2026-11-12"), ("2026-12-01", "2026-11-30"),
                              ("2028-03-01", "2028-02-29")]:
        probe = {"call_id": "date-probe:" + day, "started_at": day + "T12:00:00+03:00",
                 "turns": [{"idx": 0, "speaker": "operator", "text": "Здравствуйте, что случилось?"},
                           {"idx": 1, "speaker": "client", "text": "Вчера перестал работать роутер. Роутер полностью не работает."}]}
        response, wall = request("POST", "/v1/extract/debug?include_model_output=true", json=probe)
        probes.append({"input": probe, "wall_seconds": wall, **response.json()})
        facts = response.json()["prediction"]["facts"]
        check(f"yesterday probe {day}: correct onset", len(facts) == 1
              and facts[0]["value"] == "полностью не работает"
              and facts[0]["valid_from"].startswith(expected_day + "T"))
    save(out / "live-date-probes.json", probes)

    final, _ = request("GET", "/metrics")
    save(out / "metrics-after.json", final.json())
    latency = [c["wall_seconds"] for c in cases]
    sorted_latency = sorted(latency)
    p95 = sorted_latency[-2] + .65 * (sorted_latency[-1] - sorted_latency[-2])
    stats = {"mean": statistics.mean(latency), "median": statistics.median(latency),
             "p95_interpolated": p95, "min": min(latency), "max": max(latency)}
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
              "protocol": "8 training-fit calls over real localhost HTTP; warmup excluded; sequential CPU inference; not held-out quality",
              "backend": ready.json(), "hybrid_quality": official.evaluate(gold, predictions),
              "model_only_quality": official.evaluate(gold, model_predictions),
              "latency_wall_seconds": stats, "serial_calls_per_hour_estimate": 3600/statistics.mean(latency),
              "input_tokens": [c["meta"]["input_tokens"] for c in cases],
              "output_tokens": [c["meta"]["output_tokens"] for c in cases],
              "batch_wall_seconds": batch_time, "checks": len(checks),
              "failed_checks": [c for c in checks if not c["passed"]]}
    save(out / "summary.json", report)
    client.close()
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if report["failed_checks"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
