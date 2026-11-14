# B1 — LoRA

База: **Qwen/Qwen3-0.6B**. Обучаются LoRA-матрицы линейных слоёв через PEFT `target_modules="all-linear"`; исходные веса заморожены. Для causal LM выходная голова исключается PEFT из этого автоматического выбора. Реальное число параметров записывается в `preflight.json`.

Конфигурация: rank 64, alpha 128, dropout 0.05, learning rate 1e-4, три эпохи, микробатч 1 × накопление 16, FP32, gradient checkpointing. Loss считается только на ответе и EOS. [Полный config](config.json).

```bash
python -m baselines.train --config baselines/B1/config.json --data baselines/work/prepared --output baselines/artifacts/B1-run1 --device cuda
python -m baselines.predict --config baselines/B1/config.json --model baselines/artifacts/B1-run1/final --input baselines/work/prepared/dev.jsonl --output baselines/artifacts/B1-dev --device cuda
python -m baselines.evaluate --gold baselines/work/prepared/dev.jsonl --pred baselines/artifacts/B1-dev/predictions.jsonl --output baselines/artifacts/B1-dev/metrics.json
```

`final/` содержит адаптер и токенизатор. Для работы также нужны базовые веса закреплённой ревизии. При инференсе адаптер по умолчанию сливается с базой в памяти: дополнительные LoRA-умножения не остаются в рабочем графе. Цена загрузки/слияния учитывается отдельно от прогретого инференса.

LoRA не обещает автоматически более быстрый инференс, чем B2: после слияния архитектура одинакова. Её проверяемое преимущество — меньше обучаемых параметров и состояния оптимизатора. Сравнивать итог нужно по качеству, длине ответов, времени и памяти.

Проверены обучение/сохранение/возобновление/инференс на маленькой тестовой модели; настоящий B1 ещё не обучен. Подробности — в [отчёте](../REPORT.md).
