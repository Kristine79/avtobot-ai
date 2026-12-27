# P0.8.2 — Clean Git Repository Report

Дата: 2026-12-27  
Режим: подготовка чистого приватного репозитория (без commit/push/deploy). Старый репозиторий/remote/Vercel/production не менялись.

## 1) Резервная копия P081

- Проверена: `C:\hp\github\backups\avtoestimator_p081_20261227-020834` существует, `BACKUP_MANIFEST.json` есть, 700 файлов.
- Предыдущая также на месте: `C:\hp\github\backups\avtoestimator_p073_20261227-012147` (688 файлов, manifest).
- Новая backup в этом шаге не создавалась (P081 уже актуальна; P0.8.2 не менял код/данные кроме .gitignore/workflows/git metadata).

## 2) Архив старой Git-истории (.git)

- Архив: `C:\hp\github\backups\avtoestimator_git_archive_p082_20261227-025023`
- Содержит: полную копию старой `.git` + snapshots (`git-status.txt`, `git-branch-avv.txt`, `git-remote.txt`, `git-reflog.txt`, `ARCHIVE_INFO.txt`).
- Проверка целостности: SRC_FILES=143 DST_FILES=143, SRC_BYTES=6691084 DST_BYTES=6691084, MATCH=True.
- Внимание: архив может содержать секреты из старой истории (`.env` был в local lineage). **Не публиковать.**
- Старый GitHub репозиторий `Kristine79/avtobotairu` не удалялся и не изменялся.

## 3) GitHub Actions (автодеплой отключён в рабочей копии)

- Найдены workflows: `.github/workflows/deploy.yml`, `.github/workflows/main.yml` (оба делали GitHub Pages deploy на `push` в `main`).
- Оригиналы сохранены в архиве: `C:\hp\github\backups\avtoestimator_git_archive_p082_20261227-025023\workflows-backup/`
- В рабочей копии оба workflow переведены на `workflow_dispatch` only (автодеплой при push отключён). Это изменение только локальное, commit/push не выполнялся.

## 4) Чистая Git-история в рабочей папке

- Старый `.git` удалён из рабочей папки **только после проверенного архива**.
- Чистый репозиторий инициализирован: `git --git-dir=.git_clean --work-tree=. init -b main` → `Initialized empty Git repository in C:/hp/github/avtoestimator/.git_clean/`.
- Ограничение Windows: пустая директория `C:\hp\github\avtoestimator\.git` осталась undeletable/permission-denied (пустая, 0 файлов) и блокирует создание `.git` с обычным именем. Поэтому чистый gitdir создан как `.git_clean`.
- Как финализировать имя после освобождения блокировки (команды, выполнять вручную при необходимости):
  ```powershell
  # когда пустая .git станет удаляемой:
  Remove-Item C:\hp\github\avtoestimator\.git -Force
  Rename-Item C:\hp\github\avtoestimator\.git_clean .git
  git status
  ```
- До финализации можно работать так: `git --git-dir=.git_clean --work-tree=. status` (или установить `GIT_DIR=.git_clean`).

## 5) .gitignore / безопасность публикуемых файлов

Корневой `.gitignore` обновлён (локально): игнорируются `.env*`, python venv/cache, `python-backend/models/*.onnx`, датасет-изображения (`eval_results/images`, `eval_results_new/images`, `eval_results_independent/images`), `eval_results_multimodal/annotations/test_artifacts/`, локальные git recovery артефакты (`.git_clean/`, `.git/`), tmp/Thumbs.db.

Проверки:
- `.env`, `python-backend/.env`, `python-backend/.env.local` — игнорируются (check-ignore OK).
- ONNX модели и датасет-изображения — игнорируются.
- Секрет-скан кандидатов (текстовые файлы, шаблоны AIza/sk-/gho_/ghp_/private key/Bearer/VERCEL_OIDC_TOKEN/P07_GEMINI_API_KEY/TELEGRAM_BOT_TOKEN): **FLAGGED 0**.
- `.env.example` содержит только placeholders.

## 6) Список кандидатов на initial commit (без add/commit)

Команда проверки: `git --git-dir=.git_clean --work-tree=. ls-files --others --exclude-standard`

Итог: 700 файлов (python-backend 563, client 78, server 19, attached_assets 17, .github 2, root/other 21), 380 image-файлов, файлов >5MB нет.

Не попадают (игнорируются): `.env`, `python-backend/.env`, `python-backend/.env.local`, `.venv/node_modules/__pycache__`, `python-backend/models/*.onnx`, `eval_results/images`, `eval_results_new/images`, `eval_results_independent/images`, `test_artifacts` fake.

Требуют ручного решения перед commit:
- `attached_assets/` (17 screenshot JPG) — не секреты, но возможно лишние для публичного/продуктового репо.
- `python-backend/eval_results*/vis/*` и `eval_results_compare/vis/*` (визуализации/изображения) — не датасеты-источники, но бинарные; решить, оставлять ли в Git.
- `.replit`, `replit.md` — тех. файлы; при необходимости исключить.
- Дублирующиеся workflows `deploy.yml` и `main.yml` (оба одинаковые, сейчас manual-only).

## 7) Тесты / build

- Python backend: `.\.venv\Scripts\python.exe -m pytest -q` → **115 passed in 10.11s**.
- Frontend build: `npm run build` не выполнен успешно в текущем окружении — `node_modules` отсутствуют, `tsx` не найден (`NO_NODE_MODULES`). Установка зависимостей/изменение кода не выполнялись.
- Новые AI-запросы не выполнялись.

## 8) GitHub CLI / новое repo

- `gh` установлен: 2.85.0. Авторизован: `Kristine79` (repo/gist/read:org/workflow).
- Проверка имени: `gh repo view Kristine79/avtobot-ai` → **Could not resolve to a Repository** (репозиторий не найден, имя выглядит свободным). Репозиторий не создавался.

## 9) Точные команды (НЕ выполнять сейчас)

```powershell
# 0) Проверки
cd C:\hp\github\avtoestimator
git --git-dir=.git_clean --work-tree=. status
git --git-dir=.git_clean --work-tree=. ls-files --others --exclude-standard

# 1) Финализировать .git имя (когда пустая .git будет удаляемой)
# Remove-Item C:\hp\github\avtoestimator\.git -Force
# Rename-Item C:\hp\github\avtoestimator\.git_clean .git

# 2) Создать новый приватный репозиторий (GitHub CLI, после подтверждения)
# gh repo create Kristine79/avtobot-ai --private --source=. --remote=origin --confirm
# ИЛИ без --source/--push:
# gh repo create Kristine79/avtobot-ai --private --confirm

# 3) Привязать remote (если repo создан отдельно)
# git remote add origin https://github.com/Kristine79/avtobot-ai.git
# git branch -M main

# 4) Первый commit (ТОЛЬКО после ручной проверки списка файлов и секретов)
# git add -A
# git status
# git diff --cached --name-only
# git commit -m "Initial clean import: AvtoBot AI (frontend + python-backend + P0.8 evidence fusion)"

# 5) Push (ТОЛЬКО после подтверждения)
# git push -u origin main
```

## Ограничения / что не делалось
- Commit/push/deploy не выполнялись.
- Старый репозиторий `avtobotairu` не удалялся/не менялся.
- Vercel не менялся.
- Функциональность приложения не менялась.
- Локальные модели/датасеты не удалялись.
- P0.9 не начинался.
