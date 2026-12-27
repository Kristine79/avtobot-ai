# P0.8.3 — Initial Commit & Push Report

Дата: 2026-12-27
Состояние: initial commit выполнен, push в новый приватный репозиторий завершён.

## 1) Новый репозиторий

| Параметр | Значение |
|---|---|
| URL | https://github.com/Kristine79/avtobot-ai |
| Owner | Kristine79 |
| Visibility | **PRIVATE** (подтверждено) |
| Branch | main |
| Commit SHA | `8aaaab2` |
| Remote | origin https://github.com/Kristine79/avtobot-ai.git |

## 2) Состояние Git в рабочей папке

- **Ограничение (не исправлено):** пустая директория `C:\hp\github\avtoestimator\.git` (0 файлов) осталась заблокированной Windows (renames/rdelete = access denied). Причина: вероятно, handle какого-то node/python/opencode процесса (не удалось определить отсутствием handle64/sysinternals). Файлы процессов: много node/pwsh/python/opencode-cli процессов.
- **Рабочее решение:** чистый git dir создан как `.git_clean`. Все операции (init/add/commit/remote/push) выполнены через `git --git-dir=.git_clean --work-tree=.`.
- Старая git-история: архив `C:\hp\github\backups\avtoestimator_git_archive_p082_20261227-025023` цел.
- Резервные копии P081 и P073 на месте.

### Действие для пользователя (устранить блокировку .git)
```powershell
# После закрытия всех ненужных node/python/opencode процессов
# или после перезагрузки:
Remove-Item C:\hp\github\avtoestimator\.git -Force -Recurse
Rename-Item C:\hp\github\avtoestimator\.git_clean -NewName .git
cd C:\hp\github\avtoestimator
git status
```
До устранения все команды работают через `git --git-dir=.git_clean --work-tree=. ...`, репозиторий на GitHub синхронизирован.

## 3) Оптимизация состава репозитория

**До оптимизации (P082):** 700 кандидатов, 380 изображений.
**После оптимизации (P083):** **295 отслеживаемых файлов**, 1 изображение (favicon.png), ~9.7 MB.

Добавлены правила `.gitignore`:
- `attached_assets/` (22 скриншота, кодом не используются)
- `.replit`, `replit.md` (не используются актуальной архитектурой; Replit vite-плагины остаются в package.json)
- `python-backend/eval_results/vis/`, `eval_results_compare/vis/`, `eval_results_fusion/examples/`, `eval_results_parts_mapping/vis/`, `eval_results_parts_mapping/examples/`, `eval_results_multimodal/p08_offline/vis/` (визуализации).

Сохранено в Git:
- Frontend (client/, server/, shared/, script/, конфиги) — 103 файла
- Python backend (182 файла): код, тесты, скрипты, отчёты, журналы, манифесты, безопасные benchmark JSON, Gemini cache (37 файлов, без секретов)
- Evidence Fusion Engine (`evidence_fusion.py`, `test_evidence_fusion.py`, `scripts/run_p08_offline.py`, `eval_results_multimodal/p08_offline/`)

Исключено (локально сохранено, не в Git):
- `.env`, `.env.local`, node_modules, venv/__pycache__
- ONNX веса (4 файла, `python-backend/models/*.onnx`)
- Датсет-изображения (44+48+21 = 113 файлов)
- Визуализации и скриншоты (~350+ изображений)
- `test_artifacts/fake final holdout annotation`
- `attached_assets/`, `.replit`, `replit.md`

**Ничего физически не удалялось из рабочей папки.**

Workflows: оба `.github/workflows/deploy.yml` и `main.yml` (идентичные дубликаты) оставлены как manual-dispatch-only (push trigger убран). Оригиналы сохранены в `git_archive`. Один из workflows был бы дубликатом, но оба оставлены до отдельного решения пользователя.

## 4) Состояние staged content (безопасность)

- Секрет-скан на паттерны (API keys/tokens/private keys/Bearer/OIDC/Gemini/Telegram/SESSION_SECRET) в staged: 295 файлов, обнаружено `SESSION_SECRET=your_random_secret_here` в `.env.example` — это placeholder, не реальный секрет.
- `.env`, `python-backend/.env`, `python-backend/.env.local` не попали в staging (игнорируются).
- ONNX модели, датасет-изображения, test_artifacts, attached_assets, vis/images не попали в staging.
- Старая Git-история, `.git_clean` и резервные копии не попали.

## 5) Тесты / сборка

- Python backend: `pytest -q` → **115 passed in 13.88s**.
- Frontend: `npm install --legacy-peer-deps` выполнен (28 vulnerabilities в зависимостях — не трогать без решения). `npm run build` → успешно завершён (2565 modules, dist/public + dist/index.cjs, built in 23.87s + 578ms). `npm test` — отсутствует в скриптах.
- Новые AI-запросы не выполнялись.
- Деплой не запускался (workflows = manual dispatch only).

## 6) Способ восстановления моделей и датасетов

Неотслеживаемые артефакты (локально присутствуют, не в Git):
- **ONNX веса:** `python-backend/models/` (4 файла). Источники/SHA256 зафиксированы в `python-backend/model_registry.py`. Восстановление: скачать с HuggingFace Hub по указанным rev/URL.
- **Датсет-изображения:** `python-backend/eval_results/images`, `eval_results_new/images`, `eval_results_independent/images` (~113 файлов). Ссылки на источники и манифесты сохранены в `eval_results*_/manifest.json`.
- **Gemini cache:** 37 файлов в `eval_results_multimodal/p071_live/cache` — включены в Git (без секретов, только parsed responses + usage метаданные).
- **Полный бэкап с моделями и изображениями:** `C:\hp\github\backups\avtoestimator_p081_20261227-020834`.

## 7) Итоговая проверка

- Repo visibility: PRIVATE
- Commit SHA: `8aaaab2`
- Origin/main: синхронизирован
- Рабочее дерево: чистое (только `.git_clean/`, `.git/` под gitignore)
- Frontend: присутствует (client/ + server/ + shared/)
- Python backend: присутствует (182 файла)
- Evidence Fusion Engine: присутствует (`evidence_fusion.py`, `scripts/run_p08_offline.py`, `eval_results_multimodal/p08_offline/`)
- Автодеплой: не запущен (workflows manual-only)
- Старый репозиторий `avtobotairu`: не удалялся/не менялся
- Vercel/production: не менялись
