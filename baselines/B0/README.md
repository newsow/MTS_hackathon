# B0 — без обучения

Модель: **Qwen/Qwen3-0.6B**, закреплённая ревизия в [config.json](config.json). Веса не меняются. Используется подробная русская инструкция, два вручную составленных примера, `enable_thinking=False` и жадная генерация.

Задача B0 — измерить исходную способность модели извлекать факты в нашем формате. B0 не является большой моделью организаторов: это разные точки сравнения.

Из корня проекта:

```bash
python -m baselines.predict --config baselines/B0/config.json --input baselines/work/prepared/dev.jsonl --output baselines/artifacts/B0-dev --device cuda
python -m baselines.evaluate --gold baselines/work/prepared/dev.jsonl --pred baselines/artifacts/B0-dev/predictions.jsonl --output baselines/artifacts/B0-dev/metrics.json
```

На ноутбуке можно явно выбрать `--device cpu` и сначала `--limit 2`. Это запускает настоящую модель и скачивает её веса, а не маленькую модель из smoke-проверки. Быстрая работа на любом ноутбуке не гарантируется.

Промпт B0 длиннее промпта B1/B2 на 909 токенов на проверенном токенизаторе. Поэтому обычный B0 — практический вариант без обучения, но не чистая абляция только изменения весов. Для такой абляции предусмотрен `--prompt-mode sft`.

Интерпретация метрик и измерений — в [общем отчёте](../REPORT.md). Качество настоящего B0 ещё не измерено.
