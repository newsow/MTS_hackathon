# CompactFactExtraction — FastAPI backend

1. Установите Git и Docker Desktop с Linux containers.
2. Получите код: `git clone --branch main https://github.com/DaniilJechev/MTS_hachathon.git`.
3. Скачайте обученную модель из [командной папки Google Drive](https://drive.google.com/drive/folders/10VepMibtl2xMCwdoWTvz_1Q430lkShRi?usp=sharing). **Веса не входят в Git и Docker image.** Какой архив выбрать, куда положить файлы и как проверить их — в [инструкции по модели](app/MODEL.md).
4. Соберите и запустите контейнер по [Quick Start](README_QUICKSTART.md).
5. Дождитесь `/readyz` и откройте Swagger: <http://127.0.0.1:8767/docs>.

Проверенный checkpoint: **Selectel Qwen3-0.6B Full FT, V4, step 759, fp16 export**, формат `lines`, `HYBRID=false`. Он загружается из `app/models/full/`, подключённой в контейнер как `/models/full`. Отдельный LoRA-адаптер не нужен.

Docker с реальной моделью проверен на CPU. **GPU-инференс не проверен.** Проверка HTTP и JSON не гарантирует полноту извлечённых фактов.

[Подробности backend и ограничения](app/README_FINAL.md).
