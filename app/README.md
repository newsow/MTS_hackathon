# CompactFactExtraction API

Самостоятельный Docker/FastAPI-сервис для модели проекта. Контекст сборки — только
`app/`; обучение, датасеты и исследовательские файлы в образ не попадают.

Основной режим: **Qwen3-0.6B + обученный LoRA + консервативные правила**.
Сервис сохраняет обученный промпт, `enable_thinking=False`, greedy generation и
прежнюю сборку меток дат. Поддерживает JSON-адаптеры SFT/DPO/TAB-PO и R4 lines.
Обязательной зависимости от CUDA, bitsandbytes, FlashAttention или AVX-специфичной
квантизации нет.

## Запуск на Mac / Linux / Windows с Docker

Из корня репозитория подготовить адаптер:

```bash
python3 app/prepare_models.py
cd app
docker compose up --build
```

Скрипт по умолчанию копирует уже имеющийся
`research/dpo_tabpo/inputs/R3f_lora_v3_fast/model_best`. Эта папка не хранится в Git:
на другом компьютере передайте свой адаптер командой
`python3 app/prepare_models.py --adapter /path/to/model_best` либо положите
`adapter_config.json` и `adapter_model.safetensors` в `app/models/adapter/`.
Скрипт сохраняет SHA256 и отказывается перезаписывать другой адаптер.

При первом запуске скачивается базовая Qwen3-0.6B, закреплённая на ревизии
`c1899de289a04d12100db370d81485cdf75e47ca`; далее используется Docker volume
`model-cache`. Веса адаптера подключены только для чтения. При отсутствии адаптера
`/readyz` и извлечение возвращают `503`; сервис не подменяет его необученной моделью.

- Swagger: <http://localhost:8000/docs>
- Готовность модели: <http://localhost:8000/readyz>
- Жив ли процесс: <http://localhost:8000/healthz>
- Счётчики, время, RSS: <http://localhost:8000/metrics>

```bash
# Из app/
curl --fail-with-body http://localhost:8000/v1/extract \
  -H 'Content-Type: application/json' --data-binary @examples/call.json
```

CPU-образ собирается нативно для `linux/arm64` (Apple Silicon) и `linux/amd64`
(Intel/AMD). Не добавляйте `platform: linux/amd64` на Apple Silicon: это включит
эмуляцию. Обычный Linux-контейнер этого сервиса не использует Apple Metal/MPS;
для GPU на Mac есть нативный запуск ниже. Документация Docker о GPU passthrough:
<https://docs.docker.com/desktop/features/gpu/>.

Практический ориентир для Qwen3-0.6B FP32 — выделить Docker **8 ГБ RAM**, для
длинных звонков больше; это рекомендация с запасом, не гарантия для любого входа.
На машине с меньшей памятью доступен облегчённый режим правил. Скорость зависит
от CPU, длины диалога и числа выходных токенов; CUDA не требуется.

## Быстрая проверка без весов и PyTorch

```bash
cd app
docker compose -f compose.yaml -f compose.rules.yaml up --build
```

Этот вариант не скачивает модель. `/readyz` явно сообщает `backend=rules`, а ответ
содержит заголовок `X-Extraction-Warnings: rules_only_no_model`. Это ограниченный
экстрактор и проверка инфраструктуры; его полнота значительно ниже модельной.
Чтобы вернуться к модели: `docker compose up --build` без override-файла.

## Если браузер пишет «Unable to connect»

Адрес: **http://127.0.0.1:8000/docs** (или `localhost`, не `locallhsot`).
Корень `/` перенаправляет в Swagger. Открытие ссылки само по себе не запускает API.

```bash
docker info
docker compose -f app/compose.yaml ps
docker compose -f app/compose.yaml logs --tail=80 api
```

Если `docker info` не соединяется с daemon, сначала запустите Docker Desktop
на Mac/Windows либо Docker-службу на Linux. Команда `docker compose up --build`
должна завершить сборку и вывести `Application startup complete`.

В подготовленном рабочем каталоге можно запустить настоящую модель без Docker:

```bash
# Из корня репозитория. Использует app/.venv и уже скачанные локальные веса.
./app/run-local.sh
```

Оставьте терминал работающим; после загрузки откройте `/docs`. Проверка:
`curl http://127.0.0.1:8000/readyz`. Скрипт использует абсолютные локальные пути
к весам, а не контейнерные `/models/...` из `.env`. Настройки можно передать через
переменные окружения. После перезагрузки компьютера сервер нужно запустить снова.

## API и формат данных

`POST /v1/extract` (также `/extract`) принимает официальный звонок:

```json
{
  "call_id": "demo:1",
  "started_at": "2026-11-15T12:00:00+03:00",
  "turns": [
    {"idx": 0, "speaker": "client", "text": "Вчера домашний интернет не работает."}
  ]
}
```

`duration_sec`, `series`, `noise_level` необязательны. Номера реплик уникальны и
возрастают, но могут иметь пропуски. Пустые ASR-реплики допустимы. Время без зоны
сохраняется без зоны; дата без времени отвергается. Входное поле `facts` и прочие
посторонние поля игнорируются: эталон никогда не передаётся модели или правилам.

Ответ — тот же звонок с `facts` в официальной схеме: `object`, `attribute`, `value`,
`polarity`, `speaker`, `valid_from`, `valid_to`, `source`. Источник указывает на
исходный `idx`, а цитата строго совпадает с `text[span[0]:span[1]]` (индексы Unicode,
как в Python). Когда точный фрагмент не найден, span/quote остаются null.

| Endpoint | Назначение |
|---|---|
| `POST /v1/extract` | Официальный JSON без служебных полей |
| `POST /v1/extract/debug` | `{prediction, meta}`: время, токены, число модельных/правиловых фактов, предупреждения |
| `POST /v1/extract/batch` | `{calls: [...]}` → `{predictions: [...], meta: [...]}`, до 16 звонков |
| `GET /metrics` | Накопленные счётчики одного процесса, RSS в байтах, CPU time |

Для проверки меток дат можно явно запросить
`POST /v1/extract/debug?include_model_output=true`: в `meta.raw_model_output`
появится исходный текст модели с `from: "d-1"`, `to: null` и другими метками DSL.
Без этого параметра сырой ответ не возвращается. ISO-даты вычисляет
`service/vendor/dates.py`, а не модель. `d-1` вычитает календарный день и сохраняет
время звонка; `far` — приближение −235 дней. Правильность арифметики не гарантирует,
что модель выбрала правильную метку для конкретного события.

Пакет обрабатывается последовательно, чтобы ограничить память. Один процесс и
одна генерация одновременно; параллельный запрос получает `429` с `Retry-After`.
Лимиты: 512 реплик, 20 000 символов на реплику, 100 000 символов на звонок,
200 000 на пакет, 2 MB тела запроса. Превышение контекста возвращает `422`, без
скрытого усечения. Оборванный ответ модели сохраняет завершённые факты и сообщает
`generation_truncated` в meta/заголовке; повреждённые факты отбрасываются.

Сервер слушает localhost хоста по умолчанию. Содержимое звонков не пишется в логи.
Настоящее модельное извлечение остаётся вероятностным: валидная схема не означает
семантическую безошибочность.

## Что делает код

1. Сохраняет промпт обучения: `DATE: YYYY-MM-DD (день)` и `[idx] O:/C: текст`.
2. Запускает модель без thinking, восстанавливает завершённые JSON-объекты либо
   разбирает 8 колонок R4. При усечении R4 последняя строка отбрасывается.
3. Собирает официальный JSON старым сборщиком: говорящий из реплики, даты из
   меток, стабильные ID объектов, проверка типов/полярности/интервалов.
4. При `HYBRID=true` дополнительно извлекает явные факты в пределах фразы:
   каталожные симптомы единственного объекта, тариф клиента, номер+статус заявки,
   выполненную перезагрузку, договорённость оператора с явным согласием следующей
   реплики клиента. Предложения, вопросы, гипотезы и чужие проблемы пропускаются.
5. Нормализует даты правил: вчера/сегодня/завтра, сдвиги дней/недель, месяц назад,
   дни недели, ISO-даты, явное время (`завтра в 14:30`, `завтра после двух дня`).
   Для неоднозначного `после двух` время не выдумывается. Несколько несовместимых
   дат в одной фразе не выбираются произвольно. При неизвестной дате используется
   время звонка, как базовый fallback; это не гарантия temporal accuracy.
6. Объединяет совпавшие факты, добавляет реальные цитаты, закрывает последовательные
   состояния правил только при двух явных датах. Даты и идентичность модельных
   фактов сохраняются; точное совпадение с правилом дополняет grounding.

Правила не «исправляют» весь транскрипт перед моделью и не делают нечёткую склейку
всех услуг. Неподдержанные формулировки остаются модели. Обозначение клиента `-`
сохраняет принятую в v3 конвенцию неизвестного имени. Метка модели `far` означает
приближение −235 дней из обучения, а не извлечённую из речи точную дату.

## Настройки и другие веса

Скопируйте `.env.example` в `.env` внутри `app/` и измените нужные поля.

| Переменная | По умолчанию | Смысл |
|---|---|---|
| `MODEL_PATH` | `Qwen/Qwen3-0.6B` | HF ID или путь к полной модели внутри контейнера |
| `MODEL_REVISION` | закреплённый SHA | Игнорируется для локальной папки |
| `ADAPTER_PATH` | `/models/adapter` | Папка LoRA; пустое значение для уже объединённых весов |
| `RESPONSE_FORMAT` | `json` | `lines` только для обученного R4-адаптера |
| `DEVICE` | `cpu` | `cpu`, `auto`, `cuda`, `mps` (нативный Mac) |
| `HYBRID` | `true` | `false` — прежняя сборка модели для сравнения |
| `OFFLINE` | `false` | Запрет скачивания из HF при инференсе |
| `TORCH_THREADS` | `4` | CPU-потоки PyTorch |
| `MAX_INPUT_TOKENS` | `12288` | Лимит входа, также учитывается контекст модели |
| `MAX_NEW_TOKENS` | `1024` | Лимит генерации |
| `PORT` | `8000` | Порт хоста |

DPO/TAB-PO подключаются как обычные адаптеры поверх той же базы. Для R4 выставьте
`RESPONSE_FORMAT=lines`: меняются и системная инструкция, и парсер. Для полной
объединённой модели укажите `MODEL_PATH=/models/merged` и `ADAPTER_PATH=` в `.env`.

## Полностью офлайн после подготовки

```bash
# Из корня, Python 3.11 с huggingface-hub из requirements-model.txt
python app/prepare_models.py --download-base
cd app
MODEL_PATH=/models/base OFFLINE=true docker compose up --build
```

В текущем рабочем каталоге адаптер уже подготовлен; скачанная база находится в
`app/models/base`, а локальный `.env` настроен на неё и `OFFLINE=true`.
Веса исключены из Git и из Docker build context. Для переноса
без интернета нужны папка `models/` и заранее собранный образ (Docker build сам
требует доступ к registry/PyPI). После изменения путей перезапустите контейнер.

## NVIDIA и нативный Mac

Linux с NVIDIA Container Toolkit:

```bash
cd app
docker compose -f compose.yaml -f compose.cuda.yaml up --build
```

Нативный Mac с Apple Silicon (MPS), из корня репозитория:

```bash
python3.11 -m venv app/.venv
source app/.venv/bin/activate
pip install torch==2.7.1
pip install -r app/requirements-api.txt -r app/requirements-model.txt
python app/prepare_models.py --download-base
MODEL_PATH=app/models/base ADAPTER_PATH=app/models/adapter DEVICE=mps OFFLINE=true \
  python -m uvicorn app.service.main:app --host 127.0.0.1 --port 8000
```

На Linux для CPU устанавливайте torch через `--index-url https://download.pytorch.org/whl/cpu`.
MPS/CUDA режимы включаются явно; если устройство недоступно, readiness покажет
ошибку. `DEVICE=auto` выбирает CUDA → MPS → CPU. В Docker на Mac он выберет CPU.

## Проверка качества и воспроизводимость

```bash
# Из корня; в активном окружении Python 3.11
pip install -r app/requirements-dev.txt
python -m pytest app/tests -q

# Один настоящий вызов локальной модели, с записью времени и RSS.
python app/smoke.py --output app/outputs/smoke.json

# JSONL для официального скрипта. Выходной файл не должен уже существовать.
mkdir -p app/outputs
MODEL_PATH=app/models/base ADAPTER_PATH=app/models/adapter OFFLINE=true \
  python -m app.service.cli docs/data/val.jsonl app/outputs/predictions.jsonl
python docs/data/case_metrics.py docs/data/val.jsonl app/outputs/predictions.jsonl

# Быстрый ablation по сохранённым ответам, без новой генерации.
python app/replay.py --gold docs/data/val.jsonl \
  --raw research/dpo_tabpo/inputs/R3f_lora_v3_fast/val_raw_predictions.jsonl \
  --metrics docs/data/case_metrics.py --output app/outputs/new-replay
```

Первичная проверка на 383 исходных val, **replay сохранённых R3f-ответов**, официальный
`docs/data/case_metrics.py` из текущей ветки:

| Режим | Precision | Recall | Temporal | State | Grounding turn |
|---|---:|---:|---:|---:|---:|
| Модель, прежний сборщик | 0.5061 | 0.4721 | 0.5189 | 0.4398 | 0.7715 |
| Только правила | 0.7541 | 0.0748 | 0.3913 | 0.1605 | 0.6957 |
| Модель + правила | 0.4887 | 0.4808 | 0.5186 | 0.4575 | 0.7700 |

Гибрид улучшает state/recall с потерей precision; temporal практически не меняется.
Это сравнение постобработки, **не повторная генерация на CPU**, не скрытый тест и не
сравнение с другой версией метрик из исследовательских отчётов. Полный CPU-прогон
нужно считать отдельно. Метрики rules-only не удовлетворяют цели качества кейса.
`HYBRID=false` оставлен для честного сравнения и эксплуатации без дополнительных правил.

Происхождение кода и промптов: [service/vendor/README.md](service/vendor/README.md).
Тесты проверяют официальный корпус на совместимость схемы, отрицания, вопросы,
договорённости, даты, источники, восстановление JSON/R4, API, лимиты и отсутствие
утечки gold. Конфигурации Compose проверены; фактическая сборка контейнера и запуск
на Mac в этой среде не выполнены: Docker daemon недоступен.

Сохранённые результаты replay: [verification/replay-val.json](verification/replay-val.json).

Фактически проверено в Linux x86_64, Python 3.11 / PyTorch 2.7.1 CPU:
**86 тестов прошли** (включая дополнительные проверки DSL, строк и отказов API); все 383 промпта точно совпали с `data_dirty/val.jsonl`.
На одном полном звонке из val модель выдала **4 факта**, 228 токенов за **40.96 с**,
RSS после запроса **3.09 GB**, 4 CPU-потока, FP32; загрузка заняла 10.41 с.
Это одиночная проверка работоспособности без прогрева, не средняя latency и не
пиковая память всего корпуса. [Результат](verification/cpu-real-call-summary.json).

Расширенная проверка всех эндпоинтов настоящими HTTP-запросами, 8 train-звонков,
сравнение с эталоном, времена и DSL: [отчёт от 16.11](verification/API_AUDIT_2026-11-16.md).
Повторение: `python app/audit_api.py --output app/outputs/new-http-audit`.
Короткая HTTP-проверка примера «вчера перестал работать роутер»:
`python app/audit_dates.py --output app/outputs/new-date-probes.json`.
Конвертер проверяется отдельно без модели:
`python app/audit_contract.py --output app/outputs/new-contract-audit.json`.
