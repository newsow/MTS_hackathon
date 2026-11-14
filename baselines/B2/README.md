# B2 — полное дообучение

База: **Qwen/Qwen3-0.6B**. Обучаются все 596 049 920 параметров. В исходном плане это основной кандидат; экспериментально его превосходство пока не установлено.

Конфигурация: learning rate 2e-5, три эпохи, микробатч 1 × накопление 16, FP32, gradient checkpointing. Loss только на ответе и EOS. AdamW, cosine scheduler, warmup 5%, clipping 1.0. [Полный config](config.json).

```bash
python -m baselines.train --config baselines/B2/config.json --data baselines/work/prepared --output baselines/artifacts/B2-run1 --device cuda
python -m baselines.predict --config baselines/B2/config.json --model baselines/artifacts/B2-run1/final --input baselines/work/prepared/dev.jsonl --output baselines/artifacts/B2-dev --device cuda
python -m baselines.evaluate --gold baselines/work/prepared/dev.jsonl --pred baselines/artifacts/B2-dev/predictions.jsonl --output baselines/artifacts/B2-dev/metrics.json
```

`final/` содержит полную модель и токенизатор. Вместимость обучения на целевой GPU нужно проверить коротким запуском из общего README. Размер весов на диске не равен необходимой VRAM: при полном обучении дополнительно нужны градиенты, состояния Adam, активации и временные буферы.

Проверены изменение весов, сохранение и загрузка на маленькой тестовой модели. Полного обучения Qwen3-0.6B и измеренных результатов B2 пока нет. Подробности — в [отчёте](../REPORT.md).
