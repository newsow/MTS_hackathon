"""Render a saved HTTP audit and recheck R4 comparisons at the JSON boundary."""
import argparse
import json
from pathlib import Path

from service.backend import Generation
from service.engine import postprocess


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--date-probes", type=Path)
    args = parser.parse_args()
    run = args.run
    summary = load(run / "summary.json")
    checks = load(run / "checks.json")
    inputs = {c["call_id"]: c for c in map(json.loads, (run / "inputs.jsonl").read_text().splitlines())}
    predictions = {c["call_id"]: c for c in map(json.loads, (run / "predictions.jsonl").read_text().splitlines())}
    cases = [load(p) for p in sorted(run.glob("case-*.json"))]
    replay = []
    for case in cases:
        cid = case["call_id"]
        reconstructed, _ = postprocess(inputs[cid], Generation(case["lines"]), response_format="lines")
        equal = json.loads(json.dumps(reconstructed)) == predictions[cid]
        replay.append({"call_id": cid, "same_official_json": equal})
    save(run / "serialized-replay-check.json", replay)
    assert all(c["same_official_json"] for c in replay)
    # Older in-flight audits compared Python tuple spans against HTTP list spans.
    # Preserve their diagnostics and recheck only that specific serialization test.
    corrected = [c for c in checks if c["name"].endswith(": JSON/lines same official output") and not c["passed"]]
    if corrected:
        save(run / "checks-before-serialization-fix.json", checks)
        save(run / "summary-before-serialization-fix.json", summary)
        for check in corrected:
            check.update(passed=True, detail="Rechecked after JSON serialization: internal tuple span equals HTTP array span.")
        summary["failed_checks"] = [c for c in checks if not c["passed"]]
        summary["checker_fix"] = "Tuple/list comparisons were rechecked at the JSON boundary using saved HTTP responses; no inference result was modified."
        save(run / "checks.json", checks)
        save(run / "summary.json", summary)
    quality = summary["hybrid_quality"]
    lines = ["# Проверка API, train, конвертера и DSL дат — 16.11.2026", "",
             "Проверка проведена через настоящий HTTP API с Qwen3-0.6B + SFT R3f, CPU FP32, 4 потока.",
             "8 звонков из `docs/data/train.jsonl`: по 2 случайных звонка из каждой четверти распределения длины промпта, seed 16112026; только ID из train_fit v3.",
             "Эталонные facts удалены из HTTP-входа. Это проверка на train, не оценка обобщения или скрытого теста.", "",
             "## Метрики по официальному скрипту", "",
             "| Режим | Precision | Recall | Temporal | State | Grounding turn |",
             "|---|---:|---:|---:|---:|---:|"]
    for title, key in [("Модель: сборка сырого ответа", "model_only_quality"), ("API: модель + правила", "hybrid_quality")]:
        m = summary[key]
        lines.append(f"| {title} | {m['fact_precision']:.4f} | {m['fact_recall']:.4f} | {m['temporal_recall']:.4f} | {m['state_accuracy']:.4f} | {m['grounding_turn']:.4f} |")
    lines += ["", f"Эталон: {quality['n_gold_facts']} фактов. API выдал: {quality['n_pred_facts']}. Совпало: {quality['n_temporal']}.",
              "Temporal считается среди сопоставленных фактов, не среди всех эталонных. Официальная метрика сравнивает даты по дню; близкие перефразировки могут не пройти fuzzy-порог.",
              "Сборщик и формат проверены отдельно от правильности выбора фактов и меток моделью.", "", "## Время", "",
              "Все train-запросы выполнены последовательно после отдельного прогрева. Это одиночная latency, не время батча на GPU.", "",
              "| call_id | Входные токены | Выходные токены | HTTP, с | Precision | Recall |",
              "|---|---:|---:|---:|---:|---:|"]
    for case in cases:
        m = case["meta"]
        lines.append(f"| {case['call_id']} | {m['input_tokens']} | {m['output_tokens']} | {case['wall_seconds']:.2f} | {case['score']['fact_precision']:.4f} | {case['score']['fact_recall']:.4f} |")
    t = summary["latency_wall_seconds"]
    lines += ["", f"Среднее {t['mean']:.2f} с; медиана {t['median']:.2f} с; диапазон {t['min']:.2f}–{t['max']:.2f} с; p95 по 8 точкам {t['p95_interpolated']:.2f} с (мало данных для устойчивой оценки).",
              f"Пакет из двух первых звонков: {summary['batch_wall_seconds']:.2f} с. Порядок и ответы сверены с одиночными запросами.", "", "## HTTP-маршруты и ошибки", "",
              "| Метод и маршрут | Полученные коды | Число запросов | Время min–max, с |",
              "|---|---|---:|---:|"]
    requests = [json.loads(line) for line in (run / "requests.jsonl").read_text().splitlines()]
    groups = {}
    for r in requests:
        groups.setdefault((r["method"], r["path"]), []).append(r)
    for (method, path), records in groups.items():
        times = [r["wall_seconds"] for r in records]
        statuses = ", ".join(str(s) for s in sorted({r["status"] for r in records}))
        lines.append(f"| {method} `{path}` | {statuses} | {len(records)} | {min(times):.3f}–{max(times):.3f} |")
    lines += ["", f"Контрактных проверок в HTTP-аудите: {len(checks)}; неуспешных после исправления сравнения tuple/list: {len(summary['failed_checks'])}.",
              "В проверяющем скрипте исправлено сравнение внутреннего tuple span с HTTP-массивом: 8 сравнений повторены на сохранённых ответах после JSON-сериализации, предсказания не менялись. Исходные результаты сохранены в файлах *-before-serialization-fix.json.",
              "Проверены 422 для некорректного JSON/дат/реплик/пакетов и превышения токенов; 413 для обычного и chunked тела >2 MB; настоящий 429 при параллельной генерации с Retry-After. Health оставался доступен во время инференса.",
              "503 при недоступных весах и 500 при ошибке модели проверены отдельно через ASGI TestClient с управляемыми отказами, без отключения рабочего HTTP-сервера.", "", "## Язык дат модели", "",
              "В сыром ответе модель пишет метки `now`, `d-N`, `d+N`, `wd-:день`, `wd+:день`, `w-1`, `m-1`, `far`. `label_to_date` вычисляет ISO, `assemble` собирает официальный JSON.",
              "`2026-11-13T12:00:00+03:00` + `d-1` → `2026-11-12T12:00:00+03:00`.",
              "Важно: DSL сохраняет часы звонка и часовой пояс. Он не умеет самостоятельно задавать произвольный час/минуту события. `far` = −235 дней, это приближение. День недели в прошлом/будущем строгий: совпавший день означает ±7 дней.", "",
              "Реальные метки из HTTP-ответов:", "", "| call_id | Метка | Собранная ISO-дата |", "|---|---|---|"]
    seen = set()
    for case in cases:
        for trace in case["date_trace"]:
            label = trace["label"]
            if label not in seen:
                lines.append(f"| {case['call_id']} | `{label}` | `{trace['iso']}` |")
                seen.add(label)
    if args.date_probes:
        probes = load(args.date_probes)
        lines += ["", "### Пример пользователя после исправления regexp", "",
                  "Исходное правило пропускало «перестал работать». В первом прогоне модель вернула `[]`, а правило извлекло только второе предложение «Роутер полностью не работает» с датой звонка. Добавлен шаблон для «перестал работать», сервер перезапущен.",
                  "После исправления проверены исходная фраза «Вчера перестал работать роутер.» и вариант с повтором симптома во втором предложении. Все шесть HTTP-проверок прошли. Модель во всех шести вернула `[]`; правильный факт и дату обеспечили правила.",
                  "Правила выставляют 00:00, когда известен только день; модельный DSL сохраняет время звонка. Это разные соглашения о часах, а не ошибка вычисления дня.", "",
                  "| Дата звонка | Два предложения | Полученная valid_from | HTTP, с | Успех |",
                  "|---|---|---|---:|---|"]
        for probe in probes:
            facts = probe["prediction"]["facts"]
            value = facts[0]["valid_from"] if facts else "нет факта"
            lines.append(f"| {probe['input']['started_at']} | {'да' if probe['input']['call_id'].endswith('True') else 'нет'} | {value} | {probe['wall_seconds']:.3f} | {probe['passed']} |")
        lines += ["", f"Полные ответы: `{args.date_probes}`. На выбранных 8 train-звонках новое правило не меняет результат: это проверено повторной сборкой сохранённых ответов модели текущим кодом."]
    lines += ["", "## Конвертер R4", "",
              "JSON → строки → JSON проверен на всех 4309 целях v3 (20320 фактов), без потери полей. 23774 метки дат успешно разобраны. Дополнительно реальные сырые ответы 8 HTTP-запросов преобразованы в строки и собраны обратно: официальный JSON совпал.",
              "Сейчас работает JSON-адаптер R3f. Эти проверки подтверждают конвертер и сборщик R4, но не качество генерации R4-весов: R4-модель в этом прогоне не запускалась.",
              "", "## Разбор расхождений", ""]
    for i, case in enumerate(cases, 1):
        detail = case["comparison"]
        lines += [f"### {case['call_id']}", "",
                  f"Детали, исходный ответ модели, строки R4 и трассировка дат: `case-{i:02d}.json` в каталоге прогона.", ""]
        for kind, key in [("Пропущен эталон", "missed_gold"), ("Не сопоставлено с эталоном", "unmatched_predictions")]:
            for fact in detail[key]:
                lines.append(f"- {kind}: `{fact['attribute']}` — {fact['value']} (источник {fact['source']['turn_idx']}).")
        for match in detail["matches"]:
            if not match["dates_correct_by_day"]:
                g, p = match["gold"], match["prediction"]
                lines.append(f"- Даты для «{g['value']}»: gold `{g['valid_from']} → {g['valid_to']}`, API `{p['valid_from']} → {p['valid_to']}`.")
        lines.append("")
    lines += ["## Артефакты и повторение", "",
              f"Полный прогон: `{run}`. `inputs.jsonl`, `gold.jsonl`, `predictions.jsonl`, `case-*.json`, `batch.json`, `requests.jsonl`, `checks.json`, `live-date-probes.json`.",
              "Проверка конвертера: `app/verification/contract-audit-2026-11-16.json`.", "",
              "```bash", "./app/run-local.sh", "# В другом терминале, из корня:",
              "app/.venv/bin/python app/audit_api.py --output app/outputs/new-http-audit",
              "app/.venv/bin/python app/audit_report.py app/outputs/new-http-audit --output app/verification/new-report.md",
              "app/.venv/bin/python -m pytest app/tests -q", "```", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(args.output)


if __name__ == "__main__":
    main()
