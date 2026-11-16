# 12. Основания отчёта и открытые вопросы

## Версии источников

- API и ранние baselines: main `1297b1dc44c20020a5dcead0d863282cc1366a36`.
- training/fast/data: lines-v4-n01-n06 `6f7d40224aaf908dcc80f91797e99e48db8c4387`.
- Историческая опубликованная night-ветка: `334dc836fa216afe388d4e175aeba87185306e70`; текущие локальные night-файлы отдельно хэшированы. Нельзя автоматически считать их побайтно идентичными ветке.
- ИсторияV1–V5: пользовательские FULL_HISTORY.md, VERSION_LINEAGE.md, VERSION_COMPARISON.csv, DATA_QUALITY_HISTORY.md, EVIDENCE_INDEX.md. Локальные SHA указаны в manifest; сами документы и корпуса не публикуются этим коммитом.
- Итоговые Selectel val-метрики: таблица пользователя; API-приёмка — опубликованный README_FINAL. Эти оценки не пересчитаны в данном отчёте.

## Прямые ссылки на код обучения

- [fast/train.py](https://github.com/DaniilJechev/MTS_hachathon/blob/6f7d40224aaf908dcc80f91797e99e48db8c4387/fast/train.py)
- [fast/data_official.py](https://github.com/DaniilJechev/MTS_hachathon/blob/6f7d40224aaf908dcc80f91797e99e48db8c4387/fast/data_official.py)
- [fast/lines.py](https://github.com/DaniilJechev/MTS_hachathon/blob/6f7d40224aaf908dcc80f91797e99e48db8c4387/fast/lines.py)
- [dates.py](https://github.com/DaniilJechev/MTS_hachathon/blob/6f7d40224aaf908dcc80f91797e99e48db8c4387/src/rules/dates.py)
- [training/data.py](https://github.com/DaniilJechev/MTS_hachathon/blob/6f7d40224aaf908dcc80f91797e99e48db8c4387/training/data.py)
- [night/train.py](https://github.com/DaniilJechev/MTS_hachathon/blob/334dc836fa216afe388d4e175aeba87185306e70/night/train.py)
- [API](../app/service/engine.py), [API acceptance](../app/README_FINAL.md), [baseline package](../baselines/README.md).

Точные использованные локальные файлы и их SHA-256 перечислены в [source_manifest.json](evidence/source_manifest.json). Скопированные JSON-конфиги — свидетельства исторических рецептов; их серверные пути не являются переносимыми командами запуска и не содержат паролей/ключей. Эта папка не является новым исполняемым training-kit.

## Что проверено при составлении

Прочитаны конфиги и ключевые функции обучения, конвертации, дат, API, checkpoint и экспорта. Разделены устаревшие планы и текущая реализация. Пересчитана последняя смета 5GPU-часов. Проверены внутренняя навигация и область Git-изменений. Новое обучение, серверная инспекция, GPU-бенчмарки, переоценка всех сохранённых моделей и повторение прежней CPU-приёмки не выполнялись.

## Основные ограничения и следующие проверки

| Вопрос | Что известно | Что ещё нужно |
|---|---|---|
| Дало ли V4 устойчивый прирост? | Добавлены 316 сценариев; есть результаты сравнения | Повторные seed, групповой bootstrap, срезы цепочек |
| LoRA или Full FT лучше вообще? | Выбран конкретный FT-рецепт | Не обобщать за пределы данных/бюджета |
| Почему V5 не финальный? | Выбран V4; V5 меняет шум и targets | Разделить эффекты аугментации и очистки |
| Можно ли восстановить любое обучение? | night и Trainer имеют checkpoint-state | fast не имеет полного resume; проверить backup вне сервера |
| Ускорение 1.54× измерено? | Измерено отношение длины targets | Отдельный end-to-end latency benchmark |
| Конвертер lossless? | Для представимых полей сохраняет структуру | far/time/пустыеимена ограничивают round-trip |
| API = результат training? | Совместимый model-only проверялся на малом наборе | Полныйval через текущий runtime, отдельный hybrid |
| Достаточно 5GPU-часов для языка? | Пользовательский бюджет | Замер перевода/учителя/обучения/оценки |

## Недопустимые упрощения

«Все модели доучивались одна из другой»; «f — Full FT»; «V3 — официальный v3»; «конвертер сам понимает факты»; «ASR-копии — новые реальные звонки»; «gold-vs-gold = codec-oracle»; «100%progress = все метрики готовы»; «CPU API-проверка доказала GPU SLA»; «UZ-адаптер уже готов». Все эти формулировки неверны или не подтверждены.
