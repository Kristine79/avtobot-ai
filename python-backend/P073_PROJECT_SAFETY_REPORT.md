# P0.7.3 — Project Safety / Ground Truth / License / P0.8 Prep Report

Дата: 2026-12-27 (локальная сессия)
Статус: **read-mostly + локальные безопасные исправления по явному разрешению пользователя**. Production/стандартный детектор не менялись. Новые AI-запросы не выполнялись. Модели не обучались. Commit/push/deploy не выполнялись.

## Что было разрешено и выполнено

- Проверен корневой Git-репозиторий, remote, ветка, статус, `.gitignore`.
- Создана проверенная локальная резервная копия (код/модели/датасеты/аннотации/документация/результаты) **без** `.env` и секретов.
- Проанализированы предсуществующие изменения `../.env` (staged deletion) и `../.gitignore` (unstaged mod) — не тронуты/не откатывались.
- Дополнен корневой `.gitignore` безопасными правилами (модели/изображения датасетов/тест-артефакты/OS tmp) с сохранением кода/документации/манифестов/безопасных JSON-результатов и Gemini-кэша.
- Фиктивный `final_holdout_annotations.json` изолирован как тестовый артефакт; добавлена защита от загрузки fake-артефакта как ground truth; исправлен `serve_annotation_tool.py` (export path настраиваемый, fake_test не экспортируется); добавлен regression-тест.
- Проверен `test_sample_manifest.json` (15 фото / 57 GT bbox).
- Выполнен поиск Roboflow по рабочему дереву и всей Git-истории (все refs) с редактированием потенциальных секретов.
- Проверены HITL / HF зеркало DrBimmer car-parts-and-damage-dataset (только документация/metadata API, без скачивания больших архивов).
- Запущены все существующие тесты + новые regression-тесты.

## 1) Git / репозиторий (факт)

| Параметр | Значение |
|---|---|
| Корневой репозиторий | `C:\hp\github\avtoestimator` (`.git` присутствует) |
| Ветка | `main` |
| Remote | `origin https://github.com/Kristine79/avtobotairu.git` (fetch/push) |
| Последние локальные коммиты (`main`) | `20b681c fix: regenerate package-lock.json for Railway deployment`, `fa81ff2`, `3fbeaa4`, `839965f Initial commit` |
| Другие remote refs | `origin/main` (другая история: 237b4d0… Car Estimator/PRD), `origin/blackboxai/fix-wrangler-entry-point` (9747b48…) |
| Текущий статус | `D  .env` (staged deletion, предсуществующее), ` M .gitignore` (unstaged mod, предсуществующее + доп. правила P0.7.3), `?? python-backend/` (untracked) |

**Анализ предсуществующих изменений (не трогал):**
- `.env` — отслеживался ранее, сейчас staged deletion; файл `.env` на диске присутствует. Это соответствует намерению убрать секрет из Git, но commit не выполнялся.
- `.gitignore` — уже был модифицирован до P0.7.3 (добавлены правила для `.env`, Python, `.vercel/.local`). P0.7.3 только дополнил его правилами для ONNX/изображений датасетов/test_artifacts/tmp. Изменение совместимо, отката не было.

**Ограничение:** локальная история `main` и `origin/main` расходятся (разные lineages). Перед будущим commit/push нужна отдельная проверка стратегии (не выполнялось).

## 2) Резервная копия (проверенная)

| Параметр | Значение |
|---|---|
| Путь | `C:\hp\github\backups\avtoestimator_p073_20261227-012147` |
| Состав | `python-backend/` (код, модели, датасеты, аннотации, отчёты, результаты, Gemini cache) + выбранные root-файлы фронтенда/репо (`.gitignore`, `.env.example`, README, конфиги, `src/`, `public/`) + git-снапшоты (`git-status-snapshot.txt`, `gitignore-diff-snapshot.patch`, `git-remote-snapshot.txt`, `git-branch-snapshot.txt`) |
| Исключено | `.env`, `.env.local`, `.env.*` (кроме `.env.example`), `.venv/venv/__pycache__/.pytest_cache`, `*.pyc` |
| Файлов всего | 687 |
| Размер | 141 359 548 байт (~134.8 MB) |
| Проверка `.env` в бэкапе | 0 файлов |
| Проверка SHA256 моделей | 4/4 совпали с исходными (`model_quant.onnx`, `model_fp16w.onnx`, `cardd_yolov8s_seg_quant.onnx`, `car_parts_seg.onnx`) |
| Ключевые данные присутствуют | models=4, eval_results_new/images=44, eval_results_independent/images=48, eval_results/images=21, p071_live/cache=37 файлов |
| Манифест бэкапа | `C:\hp\github\backups\avtoestimator_p073_20261227-012147\BACKUP_MANIFEST.json` |

## 3) Исправления безопасности данных / эталонной разметки

### Изоляция фиктивного final holdout
- Исходный файл: `python-backend/eval_results_multimodal/annotations/final_holdout_annotations.json` (фиктивный: все 40 фото `damage_present=false`, `visible_parts=["front_bumper"]`, `manually_verified=true`, `manual_review_confirmed=true`, `verified_utc=2026-12-26T21:14:43.304Z`).
- Перемещён в: `python-backend/eval_results_multimodal/annotations/test_artifacts/final_holdout_annotations.FAKE_TEST.json`.
- В метаданные добавлены маркеры: `fake_test=true`, `artifact_kind="fake_test"`, `do_not_use_as_ground_truth=true`, `moved_from`, `moved_utc`.
- `final_holdout_manifest.json` **не изменялся**.

### Причина появления (по коду)
- `scripts/serve_annotation_tool.py` при `POST /api/save` автоматически записывал `eval_results_multimodal/annotations/final_holdout_annotations.json`, если `meta.status == "manually_verified"` (глобальный `EXPORT_PATH`). Любой smoke-test/ручной вызов сохранения с `manually_verified` мог перезаписать рабочий файл.
- Дополнительно: loader benchmark (`multimodal_benchmark.load_annotations_for_split`) читает **`final_holdout_annotations_TEMPLATE.json`**, а не `final_holdout_annotations.json`; поэтому фиктивный файл не использовался текущим кодовым путём benchmark, но был опасным артефактом и мог быть принят за эталон.

### Исправления
- `scripts/serve_annotation_tool.py`: добавлен настраиваемый `export_path` (server attribute + CLI `--export-file`); экспорт пишется только во временный/указанный путь; payload с `fake_test`/`artifact_kind=fake_test` не экспортируется; `atomic_write_json` создаёт родительские каталоги.
- `multimodal_benchmark.py`: `validate_final_annotations()` отклоняет артефакты с `fake_test` / `artifact_kind=fake_test` (`fake_test_artifact_not_allowed_as_ground_truth`).
- Новый regression-тест: `python-backend/test_annotation_tool.py` (4 теста).

### Regression coverage
- `test_export_uses_temp_dir_and_does_not_touch_working_annotations` — export только во временный путь, рабочий `final_holdout_annotations.json` не создаётся.
- `test_fake_test_payload_is_never_exported` — fake_test не экспортируется.
- `test_validate_final_annotations_rejects_fake_test_artifact` — loader/валидация отклоняет fake artifact.
- `test_load_final_annotations_rejects_template_until_verified` — final split остаётся заблокированным до ручной верификации шаблона.

## 4) Поиск Roboflow / старой интеграции

**Область поиска:** рабочее дерево репозитория (`C:\hp\github\avtoestimator`, включая untracked/старые папки в рабочем каталоге, кроме `node_modules/.venv/__pycache__/images/models/.git/objects`) + вся git-история (`git grep` по всем `rev-list --all`).

**Шаблоны:** `roboflow`, `detect.roboflow.com`, `serverless.roboflow.com`, `ROBOFLOW*`, `car-damage` (контекстно), `vehicle-damage`, `inference`.

**Результат:** совпадений `roboflow/ROBOFLOW/detect.roboflow.com/serverless.roboflow.com` **не найдено** ни в рабочем дереве, ни в истории Git всех refs. Значения API-ключей не выводились.

**Вывод:** в текущем репозитории и его git-истории интеграция Roboflow/Car Damage через Roboflow не обнаружена. Если она существовала в «первоначальной версии приложения», её следы отсутствуют в этом репозитории; возможные источники — другие репозитории/копии вне данного git-источника (в рабочем каталоге есть сторонние папки, но по строковому поиску Roboflow в них не найден).

## 5) Gitignore / подготовка к будущему commit

Обновлён корневой `.gitignore` (дополнение к уже существующему незакоммиченному изменению, проанализированному выше). Добавлено:
- `python-backend/models/*.onnx` — веса моделей не в обычный Git (в бэкапе сохранены).
- `python-backend/eval_results/images/`, `eval_results_new/images/`, `eval_results_independent/images/` — изображения датасетов не в обычный Git (в бэкапе сохранены).
- `python-backend/eval_results_multimodal/annotations/test_artifacts/` — локальные fake/test артефакты.
- `Thumbs.db`, `*.tmp`.

Сохранены в Git-кандидатах (не игнорируются): код, тесты, скрипты, README/отчёты/журналы, конфиги, манифесты, JSON/MD результаты benchmark, Gemini cache (`p071_live/cache`), документация.

**Проверка секретов перед включением в Git:** кэш Gemini (`37` JSON, `267507` байт) — совпадений по API-key/Authorization/Bearer/ключевым env-паттернам не найдено. `eval_results_multimodal/provider_research.json` содержит поля `api_key` с **placeholder-значениями** («New key...», «Not used.» и т.п.), не реальные секреты. `.env`/`.env.local` в python-backend присутствуют локально, но исключены из gitignore/бэкапа.

## 6) Тесты

Команда: `.\.venv\Scripts\python.exe -m pytest -q` (python-backend)

Результат: **100 passed in 10.58s** (96 существующих + 4 новых regression).

Тесты не меняли рабочие данные (новые тесты используют temp dirs), не обращались к платным API, production не запускался.

## 7) Список файлов/областей для будущего commit (без выполнения commit)

**Предсуществующие изменения (требуют отдельного решения):**
- `D  .env` — staged deletion tracked `.env` (решение уже в индексе; commit не делал).
- `M  .gitignore` — preexisting + P0.7.3 дополнения.

**Кандидаты (untracked, безопасные):**
- `python-backend/` код/тесты/скрипты/документы/конфиги/манифесты/результаты/кэш (кроме игнорируемых моделей, изображений датасетов, test_artifacts, `.venv`, `.env*`, `__pycache__`).

**Не включать:** `.env`, `.env.local`, любые секреты; `python-backend/models/*.onnx`; `eval_results*/images/`; `.venv`; `__pycache__`; `test_artifacts/`.

**Перед commit обязательно:** решить расхождение local `main` vs `origin/main`; убедиться, что staged deletion `.env` — намеренное действие; повторно проверить отсутствие секретов в новых файлах.

## 8) Ограничения / что не делалось

- Не выполнялись commit/push/deploy/переключение веток.
- Не выполнялись новые AI-запросы, не запрашивались ключи.
- Не обучались модели, не скачивались большие архивы.
- Не менялся production/стандартный детектор.
- `final_holdout_manifest.json` не изменялся.
- Старый final40 не изменялся.
- Предсуществующие `../.env` и `../.gitignore` не откатывались.
