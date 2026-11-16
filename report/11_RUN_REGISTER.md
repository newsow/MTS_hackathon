# 11. Реестр моделей и обозначений

Это справочник конфигураций и наследования, не утверждение, что каждый плановый конфиг завершён. R — идентификатор раннего прогона, f — FAST, N — ночная серия. Данные Vn и официальный scorer v2.1 не являются номерами моделей.

| Имя на дереве / имя запуска | База или родитель | Метод | Данные / формат | Бюджет и назначение |
|---|---|---|---|---|
| R1f | Qwen3-0.6B | новая LoRA |V1 JSON|3 эпохи, исходная точка |
| R2f | Qwen3-0.6B | новая LoRA |V2 JSON|3 эпохи, правки разметки/весов |
| R3f | Qwen3-0.6B | новая LoRA |V3 JSON|3 эпохи, новый gold |
| R4 | Qwen3-0.6B | новая LoRA |V3 lines|3 эпохи, формат и parser |
| N01 | R3f | продолжение LoRA |V3 JSON|300 шагов, ещё обучение |
| N02 | R3f | продолжение LoRA |V4 JSON|300 шагов, state-синтетика |
| N03 | Qwen3-0.6B | новая LoRA, AdamW |V3 JSON|300 шагов, контроль optimizer |
| N04 | Qwen3-0.6B | новая LoRA, RAdam |V3 JSON|300 шагов, optimizer |
| N05 | Qwen3-0.6B | новая LoRA, Adafactor |V3 JSON|300 шагов, optimizer |
| N06 | Qwen3-0.6B | Full FT |V3 JSON|300 шагов, все веса |
| N07 | Qwen2.5-1.5B-Instruct | LoRA |V3 JSON|300 шагов, размер/семейство |
| N08 | Qwen3-0.6B | LoRA+ |V3 JSON|300 шагов, разные LR A/B; отдельно не подписан на дереве |
| N01_lora_converter_V4 | R4 | продолжение LoRA |V4 lines|300 шагов, объединение данных и формата |
| N06_FT_converter_V4 | Qwen3-0.6B | Full FT |V4 lines|300 шагов, короткий FT |
| LoRA_converter_V4_3ep | Qwen3-0.6B | новая LoRA |V4 lines|3 эпохи, полноценный LoRA |
| FT_converter_V4_3ep V100 | Qwen3-0.6B | Full FT |V4 lines|3 эпохи, архивный Frontier |
| FT_converter_V4_3ep Selectel | Qwen3-0.6B | Full FT |V4 lines|Повтор 3 эпохи, выбранная модель |
| FT_converter_V4_4ep | best FT3ep | продолжение Full FT |V4 lines|253 шага, LR1e-5 |
| FT_converter_V4_3ep_plusV5 | best FT3ep | продолжение Full FT |V5 lines|253 шага, LR1e-5 |
| LoRA_converter_V4_3ep_plusV5 | best LoRA3ep | продолжение LoRA |V5 lines|253 шага, LR5e-5 |

## Точное дерево наследования ключевых весов

```mermaid
flowchart LR
 Q[Qwen3-0.6B] --> R1[R1f: новая LoRA V1]
 Q --> R2[R2f: новая LoRA V2]
 Q --> R3[R3f: новая LoRA V3 JSON]
 R3 --> N1[N01: ещё V3]
 R3 --> N2[N02: ещё V4]
 Q --> R4[R4: новая LoRA V3 lines]
 R4 --> C[N01_lora_converter_V4]
 Q --> F[FT_converter_V4_3ep]
 F --> F4[Продолжение V4]
 F --> F5[Продолжение V5]
 Q --> L[LoRA_converter_V4_3ep]
 L --> L5[Продолжение V5]
```

На презентационном дереве «N06 и Full FT · V3/V4» объединяет несколько разных прогонов. «LoRA V4 / строки» и «LoRA + конвертер V4» могут быть прочитаны как один запуск, хотя были продолжение R4 на 300 шагов и новая LoRA на 3 эпохи. При ответе на вопрос жюри уточнять полное имя, стартовый checkpoint и бюджет.

Не переносить старые имена R5–R9 из планового RUN_MAP на N05–N09: общего правила соответствия нет. B0/B1/B2 — отдельный ранний пакет, а не сокращения R/N.
