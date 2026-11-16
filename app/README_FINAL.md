# Исправления и проверка backend

[Quick Start](../README_QUICKSTART.md).

[Скачать модель с Google Drive, разместить файлы и проверить SHA256](MODEL.md).

## Происхождение и исправления

Исходник: `feature/fastapi-backend@f67358f78b14681ca381a6962d1d1861b9337935`.
Исправленный локальный snapshot: `fix/backend-final@1be58711494664e9b96484f1bc659562ad3bf598`.
Публикационная ветка создана от main: исходная feature-ветка содержит также обучение, датасеты и презентацию, которые не входят в этот PR.

Runtime Python, Dockerfile, Compose и requirements совпадают с проверенным snapshot. Дополнения публикации: переносимые инструкции, синтетическая T15 fixture вместо реального разговора, явные skip для отсутствующих внешних корпусов. Обучающие данные и официальный оценщик не изменены.

- Допустимое пустое `object.name=""` сохраняется для JSON и lines.
- `other` меняется только при однозначных согласованных основаниях из ID, имени, каталога и контекста. Меняется только `object.type`; ID, имя, source, даты, value, polarity и состав фактов сохраняются. Неоднозначные факты не удаляются.
- Rules/hybrid: T15 «заяфка … в работе, её взяли в работу вчера» при 22.02.2026 даёт 21.02, source=6. Дата визита больше не подменяет дату статуса, повтор без даты не перекрывает явную дату. Neural-only даты это правило автоматически не исправляет.

Регрессии покрыты `tests/test_final_fixes.py`. Публикуемая T15 fixture полностью вымышленная, без исходных account_id и имён, с тем же конфликтом «статус вчера / визит в среду».

## Реальная локальная проверка 16.11.2026

**Docker с реальной Selectel Qwen3-0.6B Full FT проверен на CPU. GPU-инференс не проверен.**

- Selectel FT_converter_V4_3ep, лучший шаг 759, полный fp16 export на V4. Это повтор Selectel, не прежний V100 checkpoint и не V5.
- Все 9 файлов checkpoint/tokenizer совпали с экспортным SHA256SUMS. SHA256 model.safetensors: `bbed7f16e47a2eabeaf8ebb8a6374681b71010bd462ab043c9382bb96d475a0e`.
- Docker Desktop 4.60.1, Engine 29.2.0, Linux amd64, Python 3.11.18, torch 2.7.1+cpu, transformers 4.51.3.
- `lines`, `HYBRID=false`, `OFFLINE=true`, CPU float32, threads=4, input=16384/output=1024, greedy/SDPA, thinking выключен. System prompt совпал с run_config.
- Neural ready, настоящий extract и debug: PASS. **77/77 HTTP-проверок PASS, 41 модельный вызов, 0 ошибок**. Все 20 ответов прошли локальную проверку schema.md, converter warnings отсутствовали.
- 20 кейсов = 16 Dev + 4 ASR, это не полный Val. По неизменному scorer v2.1: Fact P/R 72.29%, F1 72.2892%, Temporal 62.50%, State 65.38%, Grounding 85.00%. Runtime patch не понадобился.
- На 16 clean-кейсах facts совпали с сохранёнными предсказаниями этого Selectel run после того же converter. CPU float32 после fp16 export/batch=1 отличается от архивного GPU fp16-autocast/fp32 weights/batch=16; равенство не гарантируется для всех входов.
- Ready не позднее 26.4 с после docker run; mean 58.6 с / p95 114.2 с по 20 диалогам. RSS после 3.40 GB, не peak memory.
- GPU и hybrid с этой моделью: **NOT TESTED**. Перед переносом 121 unit PASS; результат публикационной копии указан в PR.

Полные HTTP-ответы, Gold/Dev, веса и логи с диалогами не публикуются. Локальные доказательства сохранены владельцем проверки в `reports/backend_final_acceptance/`; в Git включена только агрегированная сводка.

## Параметры и LoRA

Полный/merged checkpoint: `MODEL_PATH` содержит веса и tokenizer, `ADAPTER_PATH=` пустой.
Для LoRA: `MODEL_PATH` — полный базовый checkpoint с tokenizer; смонтируйте каталог адаптера read-only в `/models/adapter` и задайте `ADAPTER_PATH=/models/adapter`. Нужны `adapter_config.json` и `adapter_model.safetensors`.

`RESPONSE_FORMAT=json|lines` выбирается по обучению. `HYBRID=false` сохраняет model-only конфигурацию. Compose по умолчанию использует LoRA/JSON/hybrid: для текущего Full FT следуйте явным параметрам Quick Start.

`DEVICE=cpu|cuda|mps|auto`; CPU автоматически float32, CUDA/MPS float16. Отдельных `DTYPE` и `TOKENIZER_PATH` нет. Для CUDA нужна отдельная сборка с `--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126`, запуск с `--gpus all -e DEVICE=cuda`. Это неподтверждённая этой приёмкой конфигурация.

## Ограничения

Текст schema.md разрешает service/device/ticket/client, но официальный Gold содержит other. Публичный scorer не валидирует type/id как schema validator; отдельного исполняемого официального HTTP-валидатора нет. `OTHER_TYPE_POLICY=conservative` сохраняет неразрешённые факты с warning; `preserve` не меняет тип; `strict` после нормализации возвращает 502 при оставшихся other, без частичного успешного ответа. В архивных 383 предсказаниях оставались 6 неоднозначных other-фактов в 3 звонках: strict требует согласования.

Исправный API не означает идеальную модель: neural T15 дал старую дату 19.02 вместо 20.02 Gold, хотя последний статус 21.02/source=6 верен. Для строгого SLA нужен замер целевого сервера. GPU, закрытый валидатор и производственное качество отдельно не сертифицированы.

## Внешние тестовые материалы

Самодостаточные unit-тесты используют вымышленные примеры и не требуют весов. Три проверки требуют `data_v3/` или официальные `docs/data/` JSONL и явно SKIP при отсутствии файлов. Существующие tracked-данные в main не меняются этим PR; `.gitignore` не удаляет ранее tracked-файлы.

Полная локальная quality-проверка использовала внешний проектный `scripts/test_backend.py`, его зависимости, официальный комплект v2.1 и 20 Dev/ASR кейсов. Запросите комплект у владельца проверки. Не подменяйте официальный Gold отличающимся старым `docs/data/val.jsonl` и не передавайте Gold в HTTP prompt.
