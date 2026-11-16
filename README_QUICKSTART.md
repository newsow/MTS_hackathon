# FastAPI backend — быстрый запуск

Нужны **Docker с Linux containers**, Git и отдельный checkpoint. На Windows используйте Docker Desktop и PowerShell. Команды ниже выполняются из корня клона; путь к клону может быть любым.

## 1. Получить код и модель

```powershell
git clone --branch main https://github.com/DaniilJechev/MTS_hachathon.git
cd MTS_hachathon
docker version
New-Item -ItemType Directory -Force app/models/full
```

В выводе Docker должны быть **Client** и **Server**. Запустите Docker Desktop, если Server недоступен.

**Скачать модель: [Google Drive команды](https://drive.google.com/drive/folders/10VepMibtl2xMCwdoWTvz_1Q430lkShRi?usp=sharing). Веса не входят в Git и не скачиваются backend автоматически.** Нужен `SELECTEL_FT_converter_V4_3ep_2026-11-16.zip`; если его нет в папке или доступ закрыт, запросите этот export у обучающего участника. В ZIP папка `FT_converter_V4_3ep_fp16` находится в `SELECTEL_FT_converter_V4_3ep/results/export/`. Скопируйте её содержимое в **`app/models/full/`**. [Точная структура и команды проверки SHA256 всех 9 файлов](app/MODEL.md).

В `app/models/full/` должны лежать `config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `special_tokens_map.json`, `added_tokens.json`. Это полный Selectel Qwen3-0.6B FT: отдельная база или LoRA не нужны. Не подменяйте его исходной необученной Qwen.

## 2. Собрать и запустить

```powershell
docker build --target runtime -t compactfact-final:local app
$model = (Resolve-Path app/models/full).Path
docker run -d --name compactfact-final-test -p 127.0.0.1:8767:8000 --mount "type=bind,source=$model,target=/models/full,readonly" -e BACKEND=transformers -e MODEL_PATH=/models/full -e ADAPTER_PATH= -e RESPONSE_FORMAT=lines -e HYBRID=false -e OFFLINE=true -e DEVICE=cpu -e MAX_INPUT_TOKENS=16384 -e MAX_NEW_TOKENS=1024 -e TORCH_THREADS=4 compactfact-final:local
```

На Linux/macOS создайте каталог командой `mkdir -p app/models/full`. Сборка та же; перед `docker run` задайте `model="$(pwd)/app/models/full"` вместо PowerShell-команды. Используйте `curl` вместо `curl.exe` ниже. Сборке нужен интернет для зависимостей; модель при запуске загружается только локально.

Контейнер работает в фоне, веса подключены read-only. Если имя/порт заняты, проверьте существующий сервис; не останавливайте чужой контейнер. Docker следует выделить около 8 ГБ RAM. Это проверенный **CPU**-режим, hybrid выключен.

## 3. Проверить готовность и открыть Swagger

```powershell
docker logs compactfact-final-test
curl.exe --fail-with-body http://127.0.0.1:8767/readyz
```

Дождитесь `ready=true`, `backend=transformers`, `response_format=lines`, `hybrid=false`. При загрузке запрос временно может не пройти. `/healthz=200` сам по себе не подтверждает загрузку модели.

**Swagger: http://127.0.0.1:8767/docs**

## 4. Отправить запрос

В Git есть вымышленный демонстрационный диалог:

```powershell
curl.exe --fail-with-body -H 'Content-Type: application/json' --data-binary '@app/examples/call.json' http://127.0.0.1:8767/v1/extract
```

Ожидается HTTP200, исходный `call_id` и массив `facts`. В Swagger: **POST /v1/extract → Try it out → вставить JSON из `app/examples/call.json` → Execute**. Gold/targets в запрос не нужны. Для raw output используйте `/v1/extract/debug?include_model_output=true` с тем же телом.

## 5. Проверить новую модель

Получите новый полный checkpoint с tokenizer и его формат (`json` или `lines`) у обучающего участника. Остановите **свой** старый контейнер, выберите новое имя и повторите `docker run` с путём новой модели и правильным `RESPONSE_FORMAT`. Не меняйте формат по догадке. Для LoRA см. [подробности](app/README_FINAL.md).

Повторите `/readyz` и запрос выше. Это smoke-проверка; для quality нужны отдельные разрешённые диалоги и правильный официальный Gold. Локальные 20 Dev/ASR кейсов и их ответы намеренно не публикуются в этом PR; запросите у владельца проверки комплект `reports/backend_testing/http_cases.json` с универсальным тестировщиком и зависимостями. Его рабочее окружение не требуется для запуска Docker.

Unit-тесты без весов (Python3.11, из корня клона):

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r app/requirements-api.txt -r app/requirements-dev.txt
.venv/Scripts/python.exe -X utf8 -m pytest app/tests -q
```

На Linux/macOS используйте `python3 -m venv .venv` и `.venv/bin/python`. Тесты внешнего корпуса явно пропускаются, если файлы отсутствуют.

Остановка своего демо-контейнера:

```powershell
docker stop compactfact-final-test
```

Остановленный контейнер сохраняется. Для следующего нового запуска используйте другое `--name`; для возобновления прежнего — `docker start compactfact-final-test`.

## Что уже проверено

Backend исправлен относительно `feature/fastapi-backend@f67358f`, runtime перенесён из локальной `fix/backend-final@1be5871`. **Docker с реальной Selectel Qwen3-0.6B Full FT проверен локально на CPU: 77 HTTP-проверок PASS, 20 диалогов прошли локальную schema-проверку. GPU-инференс не проверен.** CPU mean58.6с/p95 114.2с на20 диалогах; для строгого SLA нужен отдельный замер целевого сервера.

Пустые имена объектов сохраняются; `other` исправляется только однозначно; T15 ticket status использует дату статуса, а не дату визита. Семантические ошибки модели остаются. [Исправления, параметры и ограничения](app/README_FINAL.md).
