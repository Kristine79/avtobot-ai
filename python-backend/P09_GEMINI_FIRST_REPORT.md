# P0.9 — Gemini-first Evidence Fusion & Benchmark Metrics Correction

Дата: 2026-12-27
Режим: **экспериментальный, offline-only**. Новых AI-запросов не выполнялось (0 руб).
Production, стандартный детектор и frontend не менялись. Модели не обучались и не скачивались.
Стратегия F (`evidence_fusion.py`, `p08.evidence_fusion.v1`) **не изменена**.

## 1. Что реализовано

1. **Исправление метрик benchmark** (`multimodal_benchmark.py`, функция
   `evaluate_prediction_records`): добавлены явные блоки `coverage`,
   `image_level_selective`, `image_level_end_to_end` (см. §3). Старые поля
   (`image_level` и др.) сохранены без изменений для обратной совместимости.
2. **Стратегия G — Gemini-first Evidence Fusion** (`gemini_first_fusion.py`,
   `p09.gemini_first_fusion.v1`): независимый Gemini mode B — основной
   семантический источник; CV — локализация/проверка/доп. доказательства (см. §2).
3. **Стабильный контракт повреждения** для будущего repair estimation:
   `claim_to_damage_contract()` (см. §6).
4. **Offline benchmark P0.9** (`scripts/run_p09_offline.py`): сравнение
   A / B / F / G на dev14 с исправленными метриками; результаты в отдельной
   директории `eval_results_multimodal/p09/`. Старые результаты P0.8
   (`eval_results_multimodal/p08_offline/`) не тронуты.
5. **Регрессионные тесты**: `test_gemini_first_fusion.py` (18),
   `test_p09_metrics.py` (7). Полный прогон: **140 passed** (115 до P0.9 + 25 новых).
6. **Замер производительности**: `scripts/measure_p09_perf.py` (см. §7).

## 2. Архитектурные решения (стратегия G)

- **Gemini-first**: итерация идёт по находкам LLM (mode B). Для каждой
  находки ищется лучшее CV-доказательство (совместимость типа и детали,
  one-to-one). CV присоединяется как `cv_verification` (bbox/маска/статус
  маппинга/проверка детали), но **не подменяет семантику** — тип и деталь
  claim'а берутся из Gemini.
- **Независимость mode B**: используются кэшированные ответы P0.7.1, при
  получении которых CV-контекст не передавался (зафиксировано в
  `provenance.llm_independence = mode_b_cached_response_no_cv_context_sent`).
  Никакие CV-подсказки Gemini не отправлялись.
- **Разделение выхода на 4 бакета** (каждый claim ровно в одном):
  - `primary_findings` — семантические находки Gemini с результатом
    CV-проверки (matched) или без неё (LLM-only, всегда `uncertain`);
  - `additional_candidates` — CV-only находки («возможные пропуски LLM»),
    требующие проверки, **никогда не удаляются**
    (`cv_evidence_removed: 0` на всём dev14);
  - `conflicts` — противоречия типа/детали/грубой пространственной
    локализации; обе стороны сохраняются, `conflict_never_auto_resolved`;
  - `rejected_candidates` — только при достаточных объяснимых основаниях.
    Реализовано единственное такое основание: **точный дубликат внутри
    одного LLM-ответа** (совпали канонический тип, группа детали, текст
    локализации и текст доказательства) с `duplicate_of` на сохранённый
    оригинал. На dev14 rejected = 0.
- **Не простое сложение находок**: matching one-to-one (жадный по score),
  конфликты выносятся отдельно, дубликаты не суммируются.
- **Подтверждение строже факта согласия**: `confirmed` требует
  совместимости типа и детали, отсутствия артефактов (per-damage
  `artifact_likelihood` или глобальные артефакты с
  `affects_interpretation=true`), `certainty != uncertain`, подтверждённого
  CV-маппинга и отсутствия пространственного mismatch; reason
  `agreement_is_not_proof_but_sources_consistent` сохраняется всегда.
- **Грубая пространственная проверка** (`_spatial_relation`): сопоставляет
  текстовые направления из `approximate_location` LLM (left/right/upper/lower)
  с центроидом CV bbox по сетке 3×3 — только когда известен размер кадра;
  иначе `not_computable`. Координаты для LLM не выдумываются никогда.
- **Неподдерживаемые CV-классы**: для fender / quarter panel / roof /
  rocker panel / pillar семантика Gemini сохраняется с reason
  `part_not_supported_by_current_cv_model` и `part_cv_supported=false`;
  CV-модель не заявляется как подтверждающая эти классы. (В G — только для
  известных групп; `unknown` ≠ «вне каталога».)
- **Переиспользование**: нормализация типов/деталей и matching — из
  `multimodal_guard.py` / `evidence_fusion.py` (импорт, не копия). CV Fusion
  Engine не переписывался.

## 3. Исправленные метрики benchmark

Проблема P0.8: разные знаменатели — A scored 14/14, B/F scored 13/14
(1 abstention: Gemini `damage_present=uncertain` на фото
`adqval_vehide_06012020_092915image418111` с реальным повреждением по GT).
Selective recall обоих режимов выглядел 1.0, хотя end-to-end B пропустил
повреждённое фото.

Теперь каждый отчёт по режиму содержит:

- `coverage`: `total_images`, `valid_images`, `failed_or_invalid`,
  `binary_scored`, `abstained`, `abstained_damaged`, `abstained_clean`,
  `coverage = binary_scored / valid_images`, `gt_damaged_images`,
  `gt_clean_images`;
- `image_level_selective`: TP/FP/TN/FN + `selective_precision/recall/f1/fpr`,
  политика `abstained_images_excluded_from_numerator_and_denominator` и
  предупреждение о несравнимости знаменателей между режимами;
- `image_level_end_to_end`: политика
  **`abstain_counts_as_no_damage_reported`** — abstention никогда не считается
  успешным обнаружением (damaged → FN), но и не засчитывается как корректный
  «clean» (clean → TN, т.е. просто отсутствие ложной тревоги; precision не
  меняется, т.к. положительного утверждения не было). Все режимы считаются
  по **одинаковым знаменателям**: каждое валидное изображение участвует
  (`denominator_damaged_images=12`, `denominator_clean_images=2` на dev14);
- `damage_level` (без изменений по определениям): `gt_full_match`,
  `gt_missed_full` (missed damages), `unmatched_or_extra_predictions`
  (extra/unmatched), accuracy типа/детали среди matched — арифметика
  проверена тестами-тождествами (§8).

## 4. Сравнительная таблица (dev14, offline, одни и те же 14 фото)

Image-level, **end-to-end** (одинаковые знаменатели: damaged=12, clean=2):

| Mode | Coverage | Abst (dmg/clean) | TP | FP | TN | FN | Precision | Damage recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A CV baseline | 1.0000 | 0 (0/0) | 12 | 1 | 1 | 0 | 0.9231 | 1.0000 | 0.9600 | 0.5 |
| B Gemini (cached) | 0.9286 | 1 (1/0) | 11 | 1 | 1 | 1 | 0.9167 | 0.9167 | 0.9167 | 0.5 |
| F all claims | 0.9286 | 1 (1/0) | 11 | 1 | 1 | 1 | 0.9167 | 0.9167 | 0.9167 | 0.5 |
| F confirmed+probable | 0.9286 | 1 (1/0) | 4 | 0 | 2 | 8 | 1.0000 | 0.3333 | 0.5000 | 0.0 |
| **G main (primary+conflicts)** | 0.9286 | 1 (1/0) | 11 | 1 | 1 | 1 | 0.9167 | 0.9167 | 0.9167 | 0.5 |
| **G main confirmed+probable** | 0.9286 | 1 (1/0) | 7 | 0 | 2 | 5 | 1.0000 | 0.5833 | 0.7368 | 0.0 |
| G all (вкл. доп. кандидаты) | 0.9286 | 1 (1/0) | 11 | 1 | 1 | 1 | 0.9167 | 0.9167 | 0.9167 | 0.5 |

Selective-метрики (знаменатели разные, приведены для прозрачности):
A: P 0.9231 / R 1.0 / F1 0.96 (scored 14); B: P 0.9167 / R 1.0 / F1 0.9565
(scored 13); F_all: как B; F_cp: P 1.0 / R 0.3636 / F1 0.5333;
G_main: как B; G_main_cp: P 1.0 / R 0.6364 / F1 0.7778 (scored 13).

Damage-level (GT units = 15):

| Mode | Full match | Recall | Missed | Predicted | Extra/unmatched | Type acc (matched) | Part acc (matched) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A CV | 5 | 0.3333 | 10 | 33 | 18 | 1.0000 | 0.3333 |
| B Gemini | 12 | 0.8000 | 3 | 26 | 12 | 0.9286 | 0.9286 |
| F all | 6 | 0.4000 | 9 | 38 | 23 | 1.0000 | 0.4000 |
| F conf+prob | 4 | 0.2667 | 11 | 6 | 0 | 0.8333 | 0.8333 |
| **G main** | **11** | **0.7333** | **4** | **26** | **12** | 0.9286 | 0.8571 |
| G main conf+prob | 6 | 0.4000 | 9 | 12 | 3 | 0.8889 | 0.7778 |
| G all (вкл. кандидаты) | 11 | 0.7333 | 4 | 38 | 23 | 1.0000 | 0.7333 |

Сводка G (весь dev14): claims 38 = primary 17 + additional 12 + conflicts 9 +
rejected 0; статусы: confirmed 7, probable 5, uncertain 26; needs_review 31;
требуют подтверждения пользователя 31; eligible_for_preliminary_estimate 7;
CV evidence сохранено 33/33 (удалено 0); LLM evidence 26.

## 5. Интерпретация (честно)

- **Цель исследования достигнута частично, без гарантий**: G сохранил
  семантическое преимущество Gemini (full match 11/15 против 6/15 у F_all и
  близко к 12/15 у B) и **уменьшил шум объединения** (26 predictions против
  38 у F_all при том же наборе сохранённых доказательств — ничто не скрыто:
  `G all` показывает все 38 claims, включая 12 CV-only кандидатов).
- G **не превзошёл** B по full match (11 vs 12): конфликты честно
  выносятся, а не «разрешаются» в пользу LLM. Это осознанный компромисс
  безопасности, а не регресс.
- Accepted-подмножество G (confirmed+probable) заметно полезнее, чем у F:
  e2e recall 0.5833 vs 0.3333 при той же нулевой FPR — т.е. больше реальных
  повреждений доходят до preliminary estimate при том же уровне осторожности.
- Abstention-кейс (418111) теперь виден явно: у B/F/G это e2e FN, а не
  исчезнувший из знаменателя случай.
- dev14 — маленькая dev-выборка (2 clean); FPR нестабилен (0.5 на 2 clean);
  выводы не являются финальной оценкой качества.

## 6. Контракт повреждения для repair estimation (подготовка)

`claim_to_damage_contract()` — стабильная форма на каждый claim (кроме
rejected): `damage_id`, `vehicle_part`, `damage_type`, `side`,
`severity` (только `visible_severity` из LLM; иначе `null`),
`severity_unknown`, `evidence` (ids/counts/bbox/mask), `confidence_status`,
`needs_user_confirmation`, `needs_additional_photos`, `repair_eligibility`,
`repair_cost=null`. Технология ремонта по фото не определяется
(`notes: repair_technology_not_determined_from_photo_alone`). Pricing engine
не реализован. В авто-оценку допускаются только `confirmed`
(`eligible_for_preliminary_estimate`), и это не калиброванная вероятность.

## 7. Производительность (offline, CPU, без моделей и сети)

200 прогонов × 14 изображений (2800 fusion-вызовов на движок), tracemalloc:

| Engine | ms / image | ms / 14 img | peak RAM |
|---|---:|---:|---:|
| F (`p08.evidence_fusion.v1`) | 2.295 | 32.1 | 0.0435 MB |
| G (`p09.gemini_first_fusion.v1`) | 3.159 | 44.2 | 0.0427 MB |

Дополнительная цена G: **+0.864 ms/image (+37.6 % от очень малой базы)**,
ΔRAM ≈ 0 (−0.0008 MB, шум измерения). Машиночитаемо:
`eval_results_multimodal/p09/perf.json`.

## 8. Тесты

Полный прогон: `.\.venv\Scripts\python.exe -m pytest -q` → **140 passed**
(115 до P0.9 + 25 новых). Покрыто: одинаковые знаменатели e2e; abstention на
damaged и на clean; CV-only кандидат; LLM-only находка; конфликты типа и
детали; несколько повреждений одной детали; неподдерживаемые CV классы
(fender); отсутствие координат у LLM; недоступность LLM / CV / невалидный
кэш; детерминированность; **неизменность стратегии F** (на dev14 константы
P0.8: 38 claims, статусы uncertain 32 / confirmed 6, conflicts 15,
cv+llm 21 / cv_only 12 / llm_only 5 — сверены тестом); исключение fake
ground truth (валидатор + dev-аннотации не являются fake); арифметические
тождества метрик.

## 9. Примеры (критерии отбора — в `examples.json`, не ручная подгонка)

- **Успех**: `adqval_vehide_31012020_083907image520779` — G primary
  `dent/front_door` (probable) полностью совпал с GT d1; CV дал bbox/маску,
  Gemini — семантику. Всего success-примеров: 6.
- **Конфликт (ошибка согласования)**: `adqval_vehide_02012020_103156image673083`
  — Gemini: `lamp_broken / rear light` (совпадает с GT back_light), CV
  промаппировал лампу на `tailgate` → part conflict, обе стороны сохранены,
  ушло на review. Всего конфликтов: 9.
- **Abstention**: `adqval_vehide_06012020_092915image418111` — Gemini
  uncertain (мел/маркер и отражения, affects_interpretation=true), GT
  повреждение есть; G сохранил 1 CV-only кандидата; в e2e это FN у B/F/G.
- **False positive на clean**: `drbimmer_F_Normal_FN_101` — Gemini
  `scratch/front bumper` (probable) против CV `scratch/hood` → конфликт на
  чистом фото; виден явно, не скрыт.

## 10. Ограничения

- dev14 (12 damaged / 2 clean) — не независимая финальная оценка; final40
  frozen не использовался и не настраивался; fake GT изолирован.
- B — это 14 кэшированных ответов Gemini 3.5 Flash-Lite; режимы C/D/E live
  не запускались; новых AI-запросов не было.
- Статусы confirmed/probable/uncertain — эвристики с reason codes, не
  калиброванные вероятности.
- Грубая пространственная проверка работает только при наличии размера кадра
  в CV-строке; в текущем dev14 rows размера нет → все проверки
  `not_computable` (конфликты локализации на dev14 не возникали).
- Rejection-правило намеренно узкое (только точные внутри-источниковые
  дубликаты); расширение требует отдельной валидации.
- Стоимость ремонта не считается; production не менялся.

## 11. Готовность к интеграции и следующие шаги

- G готов как **экспериментальный** слой поверх существующего API (opt-in),
  не как замена стандартного детектора. Контракт повреждения стабилен для
  будущего этапа repair estimation.
- Следующие шаги (за пределами P0.9): ручная разметка final40 → независимая
  оценка A/B/F/G на ней; политика ручного подтверждения для
  `requires_user_confirmation`; расширение CV-каталога деталей (fender/roof/
  rocker/pillar) или явное отображение «вне каталога» в UI; отдельное
  согласование pricing engine (P1.x) — не начинался.

## 12. Артефакты

- Код: `python-backend/gemini_first_fusion.py`,
  `python-backend/multimodal_benchmark.py` (метрики),
  `python-backend/scripts/run_p09_offline.py`,
  `python-backend/scripts/measure_p09_perf.py`
- Результаты: `python-backend/eval_results_multimodal/p09/`
  (`results.json`, `summary.json`, `examples.json`, `perf.json`)
- Тесты: `python-backend/test_gemini_first_fusion.py`,
  `python-backend/test_p09_metrics.py`
- Журнал: `python-backend/P09_LEARNING_JOURNAL.md`
