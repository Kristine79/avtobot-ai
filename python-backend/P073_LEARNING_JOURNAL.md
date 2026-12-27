# P0.7.3 — Learning Journal (Project Safety / GT / Licenses)

## Что было целью
Закрыть риски сохранности проекта, убрать опасный фиктивный GT-артефакт, инвентаризовать реальные аннотации, проверить лицензии/источники (включая Roboflow и HITL/HF), и подготовить минимальный безопасный план P0.8 без новых AI-запросов, обучения и изменений production.

## Что обнаружено

1. **Git-риски:** `python-backend/` был полностью untracked; корень — git-репозиторий `avtoestimator` (main, origin Kristine79/avtobotairu.git), но local main и origin/main имеют расходящуюся историю. В индексе уже было staged deletion `.env`, в worktree — изменённый `.gitignore`.
2. **Опасный GT-артефакт:** `final_holdout_annotations.json` выглядел как финальная разметка (`manually_verified=true`), но содержал одинаковые тестовые значения на 40 фото. Причина — `serve_annotation_tool.py` автоматически экспортировал payload в рабочий файл при сохранении статуса `manually_verified`.
3. **test_sample_manifest.json** оказался полезным dev-артефактом: 15 VehiDE val фото / 57 bbox, координаты валидны, но набор не независим от VehiDE/AutoDamageIQ lineage.
4. **Roboflow:** строковых следов Roboflow в репозитории и всей git-истории не найдено.
5. **HITL/HF:** HITL даёт polygon GT (parts 21 класс incl. Fender/Quarter-panel, damages 8 классов, 1812 images). HF mirror структурно похож, но есть расхождение лицензии (CC0 vs MIT) и странность meta/папок (meta классов выглядит переставленным).

## Что сделано

- Создан проверенный локальный backup (`C:\hp\github\backups\avtoestimator_p073_20261227-012147`, 687 файлов, SHA256 моделей OK, без `.env`).
- Фейковый final holdout изолирован в `test_artifacts/` с fake-маркерами.
- Добавлены защитa валидации и regression-тесты; `serve_annotation_tool.py` стал безопаснее для тестов (temp export path).
- `.gitignore` дополнен правилами для ONNX/датасетных изображений/test_artifacts (без потери кэша Gemini).
- Все тесты: **100 passed**.

## Минимальный план P0.8 (без переписывания CV Fusion)

Основа: `P08_EVIDENCE_FUSION_DESIGN.md` + существующий `multimodal_guard.py`.

1. **Не трогать** `fusion_detector.py` (CV Fusion Engine) и production default detector.
2. **Переиспользовать** из `multimodal_guard.py`: нормализацию типов/деталей, `parts_match/types_match`, selection ambiguous candidates, verdict application scaffolding.
3. Добавить тонкий слой `evidence_fusion.py` (новый модуль): входы = CV findings (A/C/D) + parts/mapping + LLM analysis/verification (из кэша/структур); выход = evidence records со статусами `confirmed_by_both / cv_only / llm_only / conflict / uncertain` и confidence bucket.
4. Сначала реализовать **оффлайн** на существующем `p071_live/cache` (без новых API): режим B/C/E replay из кэша.
5. Добавить unit-тесты на конфликтные кейсы (тип совпал/деталь нет, LLM-only, CV-only, uncertain) — без изменения рабочих данных.
6. Только после тестов подключить в benchmark/reporting слой (не в production route).

## Что не делать дальше без отдельного решения

- Не коммитить/пушить автоматически (история main расходится с origin/main).
- Не скачивать HITL/HF архив (3.31 GB) без подтверждения.
- Не запускать live Gemini до отдельного запроса.
- Не использовать fake/test artifacts и AI outputs как GT.
