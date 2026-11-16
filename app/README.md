# CompactFactExtraction FastAPI backend

Начните с [Quick Start](../README_QUICKSTART.md): получение весов, Docker, Swagger и первый запрос.

[README_FINAL.md](README_FINAL.md) описывает исправления и ограничения проверки.
Docker собирается только из `app/`, веса подключаются read-only. Runtime не зависит от обучения, Gold или SFT.

Опциональные `audit_*.py` и `replay.py` — исследовательские инструменты исходной ветки. Им нужны внешние данные и правильная версия Gold. Исторические отчёты и реальные диалоги в этот PR не включены.
