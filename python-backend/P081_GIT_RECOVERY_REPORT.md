# P0.8.1 — Git Recovery & Project Safety Report

Дата: 2026-12-27  
Режим: диагностика + локальная резервная копия. **Не выполнялись**: reset/clean/pull/merge/rebase/push --force/add/commit/push/deploy/объединение историй/новые AI-запросы/обучение моделей. `git fetch origin` выполнен (разрешено). Production/стандартный детектор не менялись.

## 1) Новая резервная копия после P0.8 (проверена)

| Параметр | Значение |
|---|---|
| Новый backup | `C:\hp\github\backups\avtoestimator_p081_20261227-020834` |
| Предыдущий backup | `C:\hp\github\backups\avtoestimator_p073_20261227-012147` (существует, не удалялся) |
| Состав | `python-backend/` (frontend-несвязанное: backend код, модели, датасеты, аннотации, Gemini cache, benchmark results, тесты, docs, Evidence Fusion Engine) + выбранные root frontend/конфиги (`src/`, `public/`, package/config/readme/license) + git snapshots |
| Исключено | `.env`, `.env.local`, `.env.*` (кроме `.env.example`), `.venv/venv/__pycache__/.pytest_cache`, `node_modules` (не копировался), `*.pyc` |
| Файлы / размер | 699 файлов, 143 145 420 байт (~136.5 MB) |
| `.env` в backup | 0 |
| SHA256 моделей | OK (4/4: car_parts_seg.onnx, cardd_yolov8s_seg_quant.onnx, model_fp16w.onnx, model_quant.onnx) |
| Ключевые артефакты | models=4, images 44/48/21, Gemini cache=37, p08_offline=3, `evidence_fusion.py`, `test_evidence_fusion.py`, `scripts/run_p08_offline.py`, P08/P073 reports присутствуют |
| Manifest | `BACKUP_MANIFEST.json` в папке backup |

## 2) Диагностика Git

### Фактическое состояние
- Repo: `C:\hp\github\avtoestimator`
- Remote: `origin https://github.com/Kristine79/avtobotairu.git` (fetch/push)
- Branch: `main` tracking `origin/main`
- Status: `D  .env` (staged deletion), ` M .gitignore` (unstaged), `?? python-backend/` (untracked)
- `git fetch origin`: выполнен, без изменений.

### Ветки/история
- `main` (local): `20b681c` — "fix: regenerate package-lock.json for Railway deployment" (`[origin/main: ahead 4, behind 6]`)
- `origin/main`: `237b4d0` — "Add product requirements document (PRD)"
- `origin/blackboxai/fix-wrangler-entry-point`: `9747b48`
- `git merge-base main origin/main`: **пусто (exit code 1)** — общего основания нет.

### Причина расхождения
Истории **несвязанные (unrelated histories)**.

- Локальный `main` был клонирован из `https://github.com/netwitch1331-commits/avtoestimator.git` (reflog: `3fbeaa4 HEAD@{2}: clone: from https://github.com/netwitch1331-commits/avtoestimator.git`), затем были fast-forward pull'ы (`fa81ff2`, `20b681c`). Линия: `839965f -> 3fbeaa4 -> fa81ff2 -> 20b681c`.
- `origin` сейчас указывает на `https://github.com/Kristine79/avtobotairu.git`, где `origin/main` имеет другую историю (Car Estimator/Vercel/PRD lineage: `1668eea... -> e69143e -> ... -> 237b4d0`).
- Поэтому local main и origin/main не имеют общего коммита: 4 локальных коммита отсутствуют в origin/main, 6 коммитов origin/main отсутствуют локально.

### Различия local main vs origin/main (выборка)
`git diff --name-status main origin/main` показывает существенные различия по frontend/server/config/workflows (в т.ч. `.env.example`, `.gitignore`, `README.md`, `api/`, `client/`, `server/`, workflows, package files, replit-related files). Это не "несколько локальных правок", а разные деревья/линии проекта.

### Почему `python-backend/` не отслеживается Git
- `python-backend/` находится в рабочем дереве как `?? python-backend/` (untracked) и **никогда не добавлялся/не коммитился** в текущей local истории.
- Вложенного git-репозитория внутри `python-backend/` нет (`.git` отсутствует).
- Корневой `.gitignore` (текущий, unstaged) игнорирует только: `python-backend/models/*.onnx`, `python-backend/eval_results/images/`, `python-backend/eval_results_new/images/`, `python-backend/eval_results_independent/images/`, `python-backend/eval_results_multimodal/annotations/test_artifacts/`, а также `.env*`, venv/pycache/pytest cache.  
  Значит код/тесты/скрипты/доки/манифесты/JSON-результаты/кэш Gemini **могут быть отслежены** после явного `git add` (который сейчас не выполнялся).

## 3) Production / Vercel / GitHub integration

Локальные факты:
- `.vercel/project.json` — нет. `vercel.json` — нет.
- GitHub Actions workflows присутствуют (`.github/workflows/deploy.yml`, `main.yml`) и оба запускают deploy на GitHub Pages при `push` в `main` (`JamesIves/github-pages-deploy-action@v4`, folder `build`, `npm ci && npm run build`).
- `package.json`: `name=rest-express`, scripts: `dev,build,start,stop,restart,check,db:push`.

Вывод (ограниченный локальными данными):
- Признаков Vercel-конфигурации в репозитории не найдено. Реальная привязка Vercel/project/domain/production branch может быть только на стороне Vercel Dashboard — **не подтверждено локально**.
- Автодеплой GitHub Pages при push в `main` в репозитории **настроен workflow-файлами** (но фактическое выполнение зависит от GitHub repo settings/secrets/permissions).
- Какая версия сейчас в production (Vercel/GitHub Pages) **нельзя достоверно определить** только по локальному репозиторию; нужно проверить Vercel Dashboard / GitHub Pages / фактический домен.

Ничего не менялось, деплой не запускался.

## 4) Секреты

### `.env` (root)
- `D  .env` в status = staged deletion (предсуществующее состояние индекса). Файл `.env` на диске локально присутствует.
- `.env` присутствует в git-истории локальной линии: добавлен в коммите `839965f` (Initial commit) и присутствует в последующих коммитах этой линии (`3fbeaa4`, `fa81ff2`, `20b681c`).
- Имена переменных в локальном `.env` (значения не выводились): `NODE_ENV`, `PORT`, `OPENAI_API_KEY`, `AI_INTEGRATIONS_OPENAI_API_KEY`, `OPENAI_BASE_URL`, `TELEGRAM_BOT_TOKEN`.
- В истории (local lineage) обнаружены следы `OPENAI_API_KEY=` / `AI_INTEGRATIONS_OPENAI_API_KEY=` в `.env` (значения отредактированы в отчёте/не выводились). **Требуется ротация** этих ключей/токенов, если они реальные.

### python-backend env
- Локальные untracked файлы: `python-backend/.env` (имя: `P07_GEMINI_API_KEY`), `python-backend/.env.local` (имя: `VERCEL_OIDC_TOKEN`). Значения не выводились. В git history не обнаружены по имени (и файлы игнорируются `.gitignore`).

### Gemini cache / JSON / benchmark logs
- `eval_results_multimodal/p071_live/cache` (37 JSON): паттерн-скан на секреты — совпадений не найдено (проверялось ранее в P0.7.3; структура cache содержит только parsed/usage/latency метаданные).
- `provider_research.json` содержит `api_key` поля с placeholder-значениями (не реальные ключи).
- Большинство `sk-` совпадений в git history — ложные срабатывания по `package-lock.json` (`queue-microtask-1.2.3.tgz`) и minified bundle; реальные секретные следы — в `.env` коммитах локальной lineage (см. выше).

## 5) Безопасная стратегия синхронизации (план, НЕ выполнять)

Цель: сохранить локальные наработки (включая `python-backend`) и не потерять GitHub историю, без force push / merge / reset / pull.

Рекомендуемый безопасный порядок (после отдельного подтверждения пользователя):

1. **Не трогать текущий `main` и индекс `.env` deletion.** Сначала убедиться, что backup P0.8.1 сохранён.
2. **Сохранить локальную линию как отдельную локальную ветку-архив** (без переключения текущей работы пользователя, без переписывания):
   - `git branch backup/local-main-20261227 20b681c` (создаёт только ссылку; не меняет файлы)
3. **Получить remote refs** (уже сделано): `git fetch origin`.
4. **Создать новую рабочую ветку от `origin/main`** для безопасной интеграции (только после подтверждения; это создание ветки, команда ниже для будущего):
   - `git switch -c integration/p08-sync origin/main`
   - *Это переключит рабочее дерево*. Перед этим нужно вынести/сохранить незакоммиченные локальные изменения (`.env` deletion в индексе, `.gitignore` mod, untracked python-backend) отдельным безопасным способом.
5. **Перенести `python-backend` и нужные локальные изменения в integration-ветку** копированием из backup/рабочей папки (не merge histories). Проверить `.gitignore` и убедиться, что секреты/ONNX/images не попадут.
6. **Проверить перед любым add/commit**: `git status`, `git diff --cached`, скан на секреты.
7. **Отдельным решением** — ротация скомпрометированных ключей (OpenAI/Telegram/Gemini/OIDC), потому что `.env` уже был в git history локальной линии.
8. **Push только новой integration-ветки** (не main, не force): `git push -u origin integration/p08-sync` — только после ручного подтверждения и проверки.
9. **Production/main не трогать** до review; PR/merge в GitHub делать вручную после проверки.

### Точные команды (будущие, НЕ выполнять сейчас)

```powershell
# 0) Проверка (read-only)
git status
git branch -avv
git log --all --graph --oneline --decorate -20

# 1) Зафиксировать локальную линию как архивную ссылку (без switch/reset)
git branch backup/local-main-20261227 20b681c

# 2) Обновить refs (без merge/pull)
git fetch origin

# 3) После сохранения незакоммиченных изменений отдельно:
#    создать integration ветку от origin/main
git switch -c integration/p08-sync origin/main

# 4) Скопировать/восстановить нужные файлы из backup или из локальной рабочей копии
#    (python-backend, нужные docs/configs). НЕ копировать .env/.env.local/venv/node_modules.

# 5) Перед любым commit/push (ручное решение)
git status
git diff
# git add <только безопасные файлы>   # НЕ выполнять без подтверждения
# git commit ...                       # НЕ выполнять без подтверждения
# git push -u origin integration/p08-sync  # НЕ выполнять без подтверждения
```

**Запрещено в этом плане:** force push, push в main, merge/rebase/pull/reset/clean, автоматическое объединение историй.

## 6) Аудит метрик P0.8

### Найденная проблема (подтверждена)
Сравнение A/B/F в отчёте P0.8 использует **разные binary-деноминаторы**:

- A: `TP+FP+TN+FN = 12+1+1+0 = 14` (binary_scored=14, abstained=0).
- B: `TP+FP+TN+FN = 11+1+1+0 = 13` (binary_scored=13, abstained=1).
- F_all: `11+1+1+0 = 13` (binary_scored=13, abstained=1).

Причина: изображение `adqval_vehide_06012020_092915image418111` (GT: damaged, 1 damage unit) в кэшированном Gemini Flash-Lite B ответе имеет `damage_present=uncertain`, `damages=0`, `photo_sufficient=true`, `additional_views_recommended=true`.  
Функция `evaluate_prediction_records()` исключает такие случаи из binary TP/FP/TN/FN как `UNCERTAIN_ABSTAIN`, но **оставляет запись в damage-level totals**.

Следствие:
- Фото не «потеряно»: оно присутствует в A/B/F (valid=14). Оно исключено только из binary-деноминатора B/F.
- Для этого фото B: `predicted_damages_count=0`, `gt_missed_full=1`. F_all: `predicted_damages_count=1` (CV-only claim сохранён), но image-level всё равно abstained (наследование uncertainty контекста LLM). F_confirmed/probable: `predicted_damages_count=0`.
- Damage-level denominators одинаковы (`gt_damages_total=15` во всех режимах), но damage-level и image-level ведут себя по-разному для abstain-case — это нужно явно документировать.

### Проверка определений
- **Missed** (`gt_missed_full`) = GT damage units без full match (type+part) после greedy matching. Считается по valid_records (включая abstained записи) — поэтому abstained damaged image даёт missed damage.
- **Extra/unmatched** (`unmatched_or_extra_predictions`) = predicted damages не сопоставленные GT после greedy matching. Это не то же самое, что FP на image-level.
- Image-level FP/FN считаются только по binary_scored (без abstain), поэтому B/F не получают FN за abstained damaged image на image-level, но получают missed на damage-level.

### Корректность вывода
- Числа в JSON согласованы с кодом; ошибка в **интерпретации/представлении сравнимости** в отчётной таблице (не показан abstain/denominator difference).
- Модели сравниваются на одинаковом наборе 14 входов, но **не на одинаковом binary-деноминаторе** для B/F из-за abstain.
- Правила Evidence Fusion Engine менять не нужно.

### Предложение исправления (не выполнять сейчас)
1. В отчётах/таблицах всегда показывать `images_binary_scored` и `images_uncertain_presence_abstained` рядом с P/R/F1.
2. Добавить отдельную строку «binary metrics excluding abstentions» и «binary metrics counting abstention as FN/FP by policy» (две политики) — без изменения модели.
3. Для F явно разделить: «LLM uncertainty» и «fusion decision» (сейчас F наследует LLM uncertainty в image-level binary abstain).
4. Добавить unit-test на abstain case (ожидаемое поведение denominator).

## 7) Рекомендация по следующему шагу

Остановиться на safety/sync решении до любого push:
- сначала ротировать ключи, упомянутые в `.env` history/local env;
- выбрать стратегию integration-ветки от `origin/main`;
- только после этого готовить безопасный commit без секретов/моделей/изображений.

P0.9 не начинался.
