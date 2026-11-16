"""Check the user's yesterday example against a running, real model API."""
import argparse
import json
from pathlib import Path
import time

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    with httpx.Client(base_url=args.url, timeout=180, trust_env=False) as client:
        client.get("/readyz").raise_for_status()
        for day, expected in [("2026-11-13", "2026-11-12"),
                              ("2026-12-01", "2026-11-30"),
                              ("2028-03-01", "2028-02-29")]:
            for suffix in ["", " Роутер полностью не работает."]:
                call = {"call_id": f"date:{day}:{bool(suffix)}",
                        "started_at": f"{day}T12:00:00+03:00",
                        "turns": [{"idx": 0, "speaker": "operator", "text": "Здравствуйте, что случилось?"},
                                  {"idx": 1, "speaker": "client", "text": "Вчера перестал работать роутер." + suffix}]}
                start = time.perf_counter()
                response = client.post("/v1/extract/debug?include_model_output=true", json=call)
                elapsed = time.perf_counter() - start
                response.raise_for_status()
                data = response.json()
                facts = data["prediction"]["facts"]
                correct = (len(facts) == 1 and facts[0]["value"] == "полностью не работает"
                           and facts[0]["valid_from"].startswith(expected + "T"))
                records.append({"input": call, "expected_day": expected, "passed": correct,
                                "wall_seconds": elapsed, **data})
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
                print(json.dumps({"day": day, "two_sentences": bool(suffix), "passed": correct,
                                  "seconds": round(elapsed, 3), "meta": data["meta"]}, ensure_ascii=False), flush=True)
    assert all(r["passed"] for r in records), "Inspect saved date predictions"


if __name__ == "__main__":
    main()
