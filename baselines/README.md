# Рабочие B0–B2 для CompactFactExtraction

**Создано 14.11.2026.** Здесь находятся код, конфигурации, проверки и подробный [отчёт](REPORT.md). Обученных весов Qwen3-0.6B и результатов её качества пока нет. Локально проверен полный цикл на случайно инициализированной маленькой Qwen3, отдельно проверены реальные данные и настоящий токенизатор основной модели.

| Вариант | Что запускается | Для чего |
|---|---|---|
| [B0](B0/README.md) | Qwen3-0.6B без обучения, инструкция и два примера | Начальная точка сравнения |
| [B1](B1/README.md) | Qwen3-0.6B + LoRA, r=64 | Дообучение ограниченного числа параметров |
| [B2](B2/README.md) | Qwen3-0.6B, полное дообучение | Основной кандидат по исходному плану |

Все команды выполняются **из корня репозитория**. Используйте отдельные имена директорий для новых запусков. Скрипты обучения и инференса отказываются перезаписывать непустой каталог.

## 1. Окружение

Рекомендуемая версия Python — 3.12; проверена 3.12.14. На Linux с V100:

```bash
python3.12 -m venv baselines/.venv
source baselines/.venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r baselines/requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Сборка CUDA 11.8 — стартовый выбор для V100. Драйвер должен поддерживать выбранную сборку. Конкретная GPU-машина в этой сессии не проверялась. [Официальные команды установки PyTorch](https://pytorch.org/get-started/previous-versions/).

Для нового окружения Windows/CPU:

```powershell
py -3.12 -m venv baselines/.venv
baselines/.venv/Scripts/python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
baselines/.venv/Scripts/python.exe -m pip install -r baselines/requirements.txt
```

В текущем рабочем каталоге окружение уже создано через `uv` и зависимости установлены. Активация не обязательна: вместо `python` в командах ниже можно использовать `baselines/.venv/Scripts/python.exe`. Скачивание модели происходит при первом настоящем запуске; понадобится интернет. В конфигурациях закреплена ревизия модели `c1899de289a04d12100db370d81485cdf75e47ca`.

## 2. Проверка и подготовка данных

```bash
python -m unittest discover -s baselines/tests -v
python -m baselines.check
python -m baselines.prepare --output baselines/work/prepared
```

Разделение по аккаунтам: **3 544 train / 382 internal dev** при seed=42. Официальный `docs/data/val.jsonl` не участвует в обучении и выборе чекпойнтов. Повторно создавать уже существующий `prepared` не требуется.

Дополнительная проверка настоящего токенизатора, без скачивания весов:

```bash
python -m baselines.token_audit --prepared baselines/work/prepared
```

Локальная проверка всей ML-цепочки, тоже без скачивания весов:

```bash
python -m baselines.smoke --output baselines/artifacts/smoke-new --report baselines/reports/smoke_report.json
```

Она создаёт крошечную случайную модель, выполняет реальное обучение B1/B2 и генерацию B0/B1/B2. Нулевые метрики такой модели ожидаемы и не характеризуют Qwen3-0.6B.

## 3. Первый запуск на GPU

Если на машине несколько GPU, сначала ограничьте видимость одной: в Linux `export CUDA_VISIBLE_DEVICES=0`, в PowerShell `$env:CUDA_VISIBLE_DEVICES='0'`. Каждый тренировочный процесс использует ровно одну GPU.

Сначала проверить B0 на десяти звонках внутреннего dev:

```bash
python -m baselines.predict --config baselines/B0/config.json --input baselines/work/prepared/dev.jsonl --output baselines/artifacts/B0-dev10 --device cuda --limit 10
python -m baselines.evaluate --gold baselines/work/prepared/dev.jsonl --pred baselines/artifacts/B0-dev10/predictions.jsonl --output baselines/artifacts/B0-dev10/metrics.json --allow-partial
```

Проверка обучения до длинного запуска:

```bash
python -m baselines.train --config baselines/B1/config.json --data baselines/work/prepared --output baselines/artifacts/B1-gpu-check --device cuda --max-steps 2 --train-limit 16 --eval-limit 2 --eval-steps 1
python -m baselines.train --config baselines/B2/config.json --data baselines/work/prepared --output baselines/artifacts/B2-gpu-check --device cuda --max-steps 2 --train-limit 16 --eval-limit 2 --eval-steps 1
```

Эти два коротких запуска нужны для проверки GPU и памяти; их чекпойнты не являются полноценными обученными бейзлайнами.

## 4. Полноценные запуски

```bash
python -m baselines.train --config baselines/B1/config.json --data baselines/work/prepared --output baselines/artifacts/B1-run1 --device cuda
python -m baselines.train --config baselines/B2/config.json --data baselines/work/prepared --output baselines/artifacts/B2-run1 --device cuda
```

Для двух V100 запустите эти команды в отдельных терминалах, выделив каждому процессу один GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python -m baselines.train --config baselines/B1/config.json --data baselines/work/prepared --output baselines/artifacts/B1-run1 --device cuda
CUDA_VISIBLE_DEVICES=1 python -m baselines.train --config baselines/B2/config.json --data baselines/work/prepared --output baselines/artifacts/B2-run1 --device cuda
```

Это независимые эксперименты. `torchrun`/DDP для текущего оценивания не поддерживается. Одновременное обучение мешает чистым замерам скорости инференса — бенчмарк запускайте отдельно.

Лучший по внутреннему dev чекпойнт сохраняется в `final/`. B1 сохраняет адаптер, B2 — полную модель. Критерий выбора — собственный `diagnostic_exact.temporal_f1`, он **не объявляется официальной метрикой соревнования**.

## 5. Финальная оценка на полном val

```bash
python -m baselines.predict --config baselines/B0/config.json --input docs/data/val.jsonl --output baselines/artifacts/B0-val --device cuda
python -m baselines.predict --config baselines/B1/config.json --model baselines/artifacts/B1-run1/final --input docs/data/val.jsonl --output baselines/artifacts/B1-val --device cuda
python -m baselines.predict --config baselines/B2/config.json --model baselines/artifacts/B2-run1/final --input docs/data/val.jsonl --output baselines/artifacts/B2-val --device cuda

python -m baselines.evaluate --gold docs/data/val.jsonl --pred baselines/artifacts/B0-val/predictions.jsonl --output baselines/artifacts/B0-val/metrics.json
python -m baselines.evaluate --gold docs/data/val.jsonl --pred baselines/artifacts/B1-val/predictions.jsonl --output baselines/artifacts/B1-val/metrics.json
python -m baselines.evaluate --gold docs/data/val.jsonl --pred baselines/artifacts/B2-val/predictions.jsonl --output baselines/artifacts/B2-val/metrics.json
```

Проверяются совпадение всех `call_id` и отсутствие дублей. Если использовали `--limit`, оценка потребует явного `--allow-partial`; частичные результаты нельзя выдавать за полный val.

Для дополнительного сравнения с одинаковым промптом:

```bash
python -m baselines.predict --config baselines/B0/config.json --prompt-mode sft --input baselines/work/prepared/dev.jsonl --output baselines/artifacts/B0-sft-dev --device cuda
```

## 6. Что смотреть в результатах

| Файл | Содержание |
|---|---|
| `predictions.jsonl` | Предсказания в JSONL: `call_id`, `facts` |
| `generations.jsonl` | Сырые ответы, номера реплик окон, ошибки разбора, время каждого звонка |
| `metrics.json` | Исходный официальный оценщик, отдельные строгие метрики, разрезы по атрибутам |
| `speed.json` | p50/p95, звонки/час, токены/с, память, устройство и время загрузки |
| `run.json` | Конфигурация, SHA-256 входа, версии пакетов и кода |
| `preflight.json` | Параметры модели, фактически использованные данные, пропущенные длинные звонки |
| `dev_evaluations/step-*/` | Генерации и качество внутреннего dev на каждом контрольном шаге |
| `training_report.json` | Loss, лучший чекпойнт, шаги оценивания, число обучаемых параметров |
| `status.json` | `running` либо `complete`; незавершённый запуск нельзя считать готовым |

## 7. Возобновление и объединение LoRA

Прерванное обучение возобновляется из существующего `checkpoint-N`. Передайте ту же конфигурацию, данные и ограничения CLI, что использовали в исходном запуске:

```bash
python -m baselines.train --config baselines/B1/config.json --data baselines/work/prepared --output baselines/artifacts/B1-run1 --device cuda --resume-from-checkpoint baselines/artifacts/B1-run1/checkpoint-N
```

`checkpoint-N` здесь нужно заменить на реальный каталог. После появления `final/` запуск считается завершённым; продолжение другого эксперимента выполняется в новой директории.

При инференсе B1 адаптер по умолчанию объединяется с базой в памяти. Можно один раз сохранить объединённые веса:

```bash
python -m baselines.merge --adapter baselines/artifacts/B1-run1/final --output baselines/artifacts/B1-merged --device cpu
```

Ограничения, объяснения решений, проверенные числа и план сравнения подробно изложены в [REPORT.md](REPORT.md).
