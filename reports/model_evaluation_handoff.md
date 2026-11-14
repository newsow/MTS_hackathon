# Оценка моделей SFT v1 / v2

Эта система оценивает компактные JSON-ответы моделей на **одном оригинальном Val: `docs/data/val.jsonl`, 383 звонка / 1845 фактов**. Она использует неизменный официальный `docs/data/case_metrics.py` и существующий `docs/data/baseline_pred.jsonl`.

`Model v1` / `Model v2` здесь обозначают модели на двух версиях SFT-данных. Это не обозначения способов обучения B1/B2 из `baselines/`. Код обучения, codec и команды участников в `baselines/` не изменяются.

## Что передать после обучения

- `model_v1_val_predictions.jsonl` и `model_v2_val_predictions.jsonl`: по одному сырому ответу на каждый из 383 call_id.
- Конфигурации обучения и генерации, seed, идентификаторы исходной модели/tokenizer и итогового checkpoint, хеши SFT-датасетов, версии кода/библиотек, число обрезанных генераций.

Каждая строка файла предсказаний — JSON-объект. `prediction` — **строка с сырым ответом**, а не разобранный массив:

```json
{"call_id":"<call_id из docs/data/val.jsonl>","prediction":"[]"}
```

Непустой ответ — массив объектов с ключами `t,o,on,a,v,p,from,to`:

```json
[{"t":1,"o":"device","on":"роутер","a":"service_state","v":"нет связи","p":1,"from":"d-1","to":null}]
```

Это иллюстрация структуры, не предсказание для конкретного звонка. `t` — существующий `idx` реплики; `o` — `service/device/ticket/client/other`; `a` — `service_state/tariff/ticket_status/action/agreement`; `p` — целое ±1; `on` и `v` — непустые строки. Все восемь ключей обязательны.

Метки даты: `now`, `d-N`, `d+N` (N — положительное целое без ведущих нулей), `wd-:пн` / `wd+:пн` и остальные дни `вт,ср,чт,пт,сб,вс`, `w-1`, `m-1`, `far`. `to` также может быть JSON null. Нельзя подставлять ISO-дату или `d0` вместо метки. Weekday строго прошлый/будущий; `m-1` — календарный месяц; `far` — минус 235 дней. Время и timezone берутся из исходного started_at. Конец интервала не раньше начала.

В `prediction` сохраняйте **только новые сгенерированные токены**, без входного prompt. Сохраняйте также обрезанные, невалидные и Markdown-ответы: не исправляйте их, не удаляйте звонки и не выбирайте лучший ответ из повторных попыток. Пустой валидный ответ — строка `"[]"`. Старое имя `target` поддерживается как alias, но для передачи используйте `prediction`, чтобы не перепутать генерацию с эталоном.

## Как получить входы и сохранить ответы

Python **3.10+**. Для оценки достаточно стандартной библиотеки; torch/transformers не нужны. Подготовленные SFT-файлы и локальные отчёты для запуска оценивания также не нужны.

Для моделей на наших SFT v1/v2 используйте тот же текст prompt. `prompt_for()` сохранён из подготовки данных и читает только дату и реплики, не Gold-факты. Обвязка вокруг уже настроенной функции inference `generate(prompt) -> str`, запускаемая из корня репозитория:

```python
import json
from src.data.common import prompt_for

# generate — функция вашего inference-кода с загруженным checkpoint,
# согласованным chat template и одинаковыми параметрами decoding у v1/v2.
with open("docs/data/val.jsonl", encoding="utf-8") as src, \
     open("model_v1_val_predictions.jsonl", "x", encoding="utf-8", newline="\n") as dst:
    for line in src:
        call = json.loads(line)
        completion = generate(prompt_for(call))
        if not isinstance(completion, str):
            raise TypeError("Expected raw completion text")
        dst.write(json.dumps({"call_id": call["call_id"], "prediction": completion},
                             ensure_ascii=False, allow_nan=False) + "\n")
```

Повторите с checkpoint v2 и другим именем выходного файла. Сохраните файлы вне Git, например в уже игнорируемом `outputs/`. Если используете выданный отдельно `data/sft/val.jsonl`, модели передаётся только `row["prompt"]`, никогда `target`, `weight` или `n_suspicious`. Train Dev используется для выбора checkpoint; его ответы не заменяют итоговый Val.

## Сравнение двух моделей

Все команды — из корня репозитория:

```bash
python src/evaluation/compare_models.py --pred-v1 model_v1_val_predictions.jsonl --pred-v2 model_v2_val_predictions.jsonl --output-dir outputs/evaluation/run_001
```

Нужен новый/пустой каталог. Существующие результаты и ручные решения не перезаписываются. Поддержан также запуск `python -m src.evaluation.compare_models ...`.

Обвязка проверяет состав Val **для обеих моделей до оценивания**. Затем существующий анализатор вызывает assembler, считает официальные метрики и диагностику. Отдельный запуск CLI `case_metrics.py` на полной схеме должен дать точно те же числа. Gold-факты не участвуют в восстановлении предсказания; используются только реплики и метаданные звонка.

| Файл результата | Содержание |
|---|---|
| `comparison.md`, `comparison.csv`, `comparison.json` | Все 12 официальных показателей/счётчиков, пересчитанный baseline, v1, v2, разность v2−v1 |
| `by_attribute_comparison.csv` | Precision/Recall/F1, TP/FP/FN и количества по каждому атрибуту |
| `diagnostics_comparison.csv` | dated_gold_recall и количества ошибок; это дополнительные диагностические показатели |
| `coverage.csv` | Покрытие, пустые факты, отклонённые ответы/факты |
| `model_v*/analysis/predictions_scored.jsonl` | Полная схема, пригодная для официального оценщика |
| `model_v*/analysis/` | Ошибки дат, состояний и источников, FP/FN с репликами, `review_top30.csv` |
| `model_v*/input_diagnostics.json` | Пропуски и особо повреждённые ответы с исходным текстом |
| `model_v*/analysis/rejected_compact.jsonl` | Ошибки разбора и факты, отклонённые assembler |
| `manifest.json` | Записывается последним: успешное завершение, SHA256 входов и результатов |

У основной оценки должен быть статус `complete`. Разности в исходных единицах, не процентах. `null` — неопределённая метрика, не ноль; в CSV это пустая ячейка, в Markdown `—`.

Служебный [reference_checksums.json](../src/evaluation/reference_checksums.json) фиксирует Val, оценщик, baseline и модули преобразования. Проверка допускает только CRLF/LF-различия Git checkout; остальные байты должны совпадать. Нормализованный SHA256 Val: `fb0dd73bba4b642ca18538751ce4a64d40a569aa7edd1a2a2b595af3c6b6ca83`. В provenance отдельно сохраняются фактические байтовые хеши конкретного checkout. Манифесты локальной подготовки SFT не требуются.

## Совместимость с существующим baselines/

`baselines.predict` уже пишет полную схему в `predictions.jsonl`. Её можно анализировать напрямую:

```bash
python src/evaluation/analyze_errors.py --pred baselines/artifacts/B1-val/predictions.jsonl --prediction-format schema --output-dir outputs/evaluation/B1-errors
```

Новый `compare_models.py` предназначен для **нашего компактного JSON**, а не для оконных ответов/codec из `baselines/generations.jsonl`. Не переименовывайте поля этих генераций для обхода несовпадения форматов. Для сравнения существующих полных схем B0/B1/B2 остаётся действующий `baselines.evaluate`; дополнительный анализ ошибок выполняется командой выше.

Проверка анализатора на уже имеющемся baseline:

```bash
python src/evaluation/analyze_errors.py --pred docs/data/baseline_pred.jsonl --prediction-format schema --output-dir outputs/evaluation/baseline
```

Прямой официальный запуск после сборки компактного ответа:

```bash
python docs/data/case_metrics.py docs/data/val.jsonl outputs/evaluation/run_001/model_v1/analysis/predictions_scored.jsonl --json outputs/evaluation/run_001/official_recheck.json
```

`assemble.py` — функция `assemble(call, target_json)`, а не CLI для JSONL. Напрямую `case_metrics.py` принимает полную схему (`call_id`, `facts`), не строки компактных ответов.

## Ошибки и ограничения

- Повреждённая **внешняя** JSONL-строка, дубликат/неизвестный call_id или prediction не строка: ошибка передачи, оценка не начинается.
- Не хватает call_id: строгий запуск прекращается. Для диагностического прогона есть `--allow-missing-calls`: отсутствующие звонки дают пустые факты и FN на **всём Val**, статус становится `incomplete_predictions_scored_on_full_val`.
- Невалидный **внутренний** JSON, объект/null вместо массива, обрезанный ответ или Markdown: пустые факты для звонка, ошибка журналируется.
- Невалидный факт, пропущенный ключ, неправильная метка, неизвестная реплика или обратный интервал: отклоняется только этот факт; валидные соседние сохраняются.
- NaN/Infinity, переполнение чисел, чрезмерная вложенность, одиночный Unicode-суррогат: весь ответ отклоняется; исходный текст сохраняется в input_diagnostics, в scoring используется пустой результат. Это защита от ошибок сериализации, не восстановление JSON.
- Синтаксически допустимая, но неверная дата/реплика сохраняется и попадает в ошибки дат/источников при сопоставлении.

Отклонённые факты не являются FP в восстановленной схеме. Поэтому Precision нужно смотреть вместе с Recall, покрытием и журналом отклонений. Валидный `[]` не ошибка формата; ненайденные Gold-факты дают FN.

`temporal_recall` и `grounding_turn` условны по совпавшим фактам: смотрите также fact_recall, n_temporal и dated_gold_recall. У oracle нашего компактного формата temporal = 0.9003 и state_accuracy = 0.8925; известные ограничения far и выбора состояния в официальном оценщике сохранены. Это **не результаты обученных моделей**. `grounding_span` обычно null, поскольку assembler оставляет source.span/quote равными null; speaker берётся из указанной реплики.

Сохранённый `docs/data/baseline_metrics.json` содержит опубликованные организатором числа, отличающиеся от пересчёта на текущих файлах. Он не перезаписывается: анализатор показывает обе версии, а сравнение моделей использует пересчитанный baseline.

## Проверки кода

Для тестов нужен pytest; в ML-окружение он не входит автоматически:

```bash
python -m pip install pytest
python tests/run_evaluation_tests.py
python -m unittest discover -s baselines/tests -v
```

Тесты оценки не запускают обучение и не скачивают модели. Результаты прогонов, файлы предсказаний, SFT и checkpoints не добавляйте в Git; `outputs/` уже игнорируется репозиторием.

Перед сравнением качества отдельно проверьте одинаковые исходную модель/tokenizer, гиперпараметры, training/generation seed, Dev и критерий выбора checkpoint, параметры decoding и обработку truncation. Вес `weight` должен реально участвовать в loss или согласованном sampling, а prompt/padding — маскироваться в loss. Сами предсказания не доказывают равенство условий обучения; обвязка его не заявляет. При официальной оценке `weight` не применяется.
