# Где взять модель и как подключить её

## 1. Скачать checkpoint

**[Google Drive команды — папка с моделью](https://drive.google.com/drive/folders/10VepMibtl2xMCwdoWTvz_1Q430lkShRi?usp=sharing)**

Это ссылка, предоставленная владельцем проекта. Если Google просит доступ, запросите его у владельца папки. Анонимная доступность и текущее содержимое Drive из среды проверки не подтверждены; локальный Docker проверен на полученном отдельно архиве, указанном ниже.

Ищите **`SELECTEL_FT_converter_V4_3ep_2026-11-16.zip`**. Внутри нужна папка:

```text
SELECTEL_FT_converter_V4_3ep/results/export/FT_converter_V4_3ep_fp16/
```

Если в Drive нет этого архива или файлы не проходят проверку ниже, запросите у обучающего участника именно этот export. Другой checkpoint может иметь иной формат ответа. Не подменяйте его базовой Qwen из Hugging Face.

Это **полная обученная модель Qwen3-0.6B**, лучший checkpoint step 759, экспорт fp16. База и LoRA отдельно не нужны. `app/prepare_models.py` предназначен для другого сценария — LoRA; для этого Full FT запускать его не нужно.

## 2. Разместить файлы

Распакуйте архив и скопируйте **содержимое** `FT_converter_V4_3ep_fp16`, а не саму вложенную папку, в `app/models/full/` внутри клона репозитория:

```text
MTS_hachathon/
  app/
    models/
      full/
        config.json
        generation_config.json
        model.safetensors
        tokenizer.json
        tokenizer_config.json
        vocab.json
        merges.txt
        special_tokens_map.json
        added_tokens.json
```

Веса остаются локально. `app/models/` и архивы исключены из Git. Docker image также не содержит веса: при запуске папка подключается read-only.

## 3. Проверить, что скачан тот же export

В Git сохранён [MODEL_SHA256SUMS.txt](MODEL_SHA256SUMS.txt) с SHA256 девяти файлов проверенной модели. Хеши взяты из экспортного манифеста и ранее сверены с локальными файлами. Некорректная самоссылка исходного манифеста на собственный пустой файл сюда не перенесена.

**PowerShell**, из корня репозитория:

```powershell
$ErrorActionPreference = 'Stop'
$checked = 0
Get-Content app/MODEL_SHA256SUMS.txt | ForEach-Object {
    $expected, $filename = $_ -split '\s+', 2
    $path = Join-Path app/models/full $filename
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing: $path" }
    $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) { throw "SHA256 mismatch: $path" }
    $checked++
}
if ($checked -ne 9) { throw "Expected 9 files, checked $checked" }
Write-Host 'PASS: all 9 checkpoint/tokenizer files match'
```

**Linux**, из корня репозитория:

```bash
(cd app/models/full && sha256sum --check ../../MODEL_SHA256SUMS.txt)
```

При несовпадении не запускайте этот набор как проверенный checkpoint: сначала уточните версию или повторите скачивание.

## 4. Запустить Docker

Следуйте [Quick Start, раздел 2](../README_QUICKSTART.md#2-собрать-и-запустить). Используйте явную команду `docker run` из него:

| Параметр | Значение для этого checkpoint |
|---|---|
| Host directory → container directory | `app/models/full/` → `/models/full`, read-only |
| `MODEL_PATH` | `/models/full` |
| `ADAPTER_PATH` | пустой |
| `RESPONSE_FORMAT` | `lines` |
| `HYBRID` | `false` |
| `OFFLINE` | `true` |
| `DEVICE` | `cpu` — проверенный режим |
| `MAX_INPUT_TOKENS` / `MAX_NEW_TOKENS` | `16384` / `1024` |
| `TORCH_THREADS` | `4` |

Backend читает checkpoint и tokenizer из `MODEL_PATH` при загрузке. Он **не скачивает модель с Google Drive**. Интернет нужен для первоначальной сборки зависимостей Docker; инференс этой конфигурации использует локальные файлы.

Обычный `docker compose up` без настройки использует другие defaults (base + LoRA, JSON, hybrid). Для этого Full FT используйте параметры Quick Start. `/healthz` проверяет доступность сервиса; готовность модели проверяйте через `/readyz`.
