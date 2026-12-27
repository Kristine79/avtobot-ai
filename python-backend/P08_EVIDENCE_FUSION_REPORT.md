# P0.8 — Evidence Fusion Engine (offline) Report

Дата: 2026-12-27  
Режим: **экспериментальный, offline-only**. Новых AI-запросов нет (0 руб). Production/стандартный детектор не менялись. Модели не обучались/не заменялись.

## 1. Что реализовано

Добавлен детерминированный слой `evidence_fusion.py` (версия `p08.evidence_fusion.v1`), который объединяет:

- CV evidence: сохранённые результаты P0.6 (`eval_results_parts_mapping/results.json`, Fusion C + Car Parts + Damage-to-Part Mapping) — bbox/part/mapping/confidence/reasons.
- LLM evidence: **кэшированные** ответы Gemini 3.5 Flash-Lite mode B (P0.7.1), 14/14 файлов dev14, без сетевых вызовов.
- Контекст фото: `image_quality`, `photo_sufficient`, `insufficiency_reasons`, `artifacts`, `uncertainty`.

Выход на каждый claim:
- `claim_id` (детерминированный), `canonical_type`, `part_group`, `side` (только если явно подтверждён источником/меткой),
- `bbox_xyxy`/`mask_present` (только из CV; для LLM-only координаты не придумываются),
- source confidences (CV confidence/mapping confidence, LLM certainty/severity),
- provenance (CV/LLM source + model/mode/engine_version),
- `status` (`confirmed`/`probable`/`uncertain`/`rejected`) + reason codes,
- `needs_review`, `needs_additional_photos`, `conflict`,
- `repair_eligibility` (`eligible_for_preliminary_estimate` / `requires_user_confirmation` / `excluded_from_auto_estimate`),
- `repair_cost=null` (не считается).

Переиспользованы существующие функции `multimodal_guard.py`: `normalize_damage_type`, `types_match`, `part_groups_from_text`/`normalize_cv_part`, `extract_cv_findings`, `extract_llm_damages`. CV Fusion Engine (`fusion_detector.py`) не переписывался.

## 2. Правила (фактически реализованные)

- LLM рассматривается как независимый семантический источник (mode B cache). CV — источник локализации/маппинга/доп. подтверждения.
- **Согласие не считается доказательством**: даже `confirmed` содержит reason `agreement_is_not_proof_but_sources_consistent`; статус не является калиброванной вероятностью.
- **CV-only не удаляется** при отсутствии подтверждения LLM (`cv_only_evidence`, `cv_not_removed_without_llm_confirmation`).
- **LLM-only не подтверждается автоматически** (`llm_only_not_auto_confirmed`, `uncertain`, без координат).
- Конфликты type/part/артефакты/плохое фото → `uncertain`/`needs_review`, conflict=true.
- One-to-one matching (жадный по score), дубликаты/лишние LLM claims не сливаются в одно подтверждённое повреждение.
- Разные физические повреждения не сливаются только по совпадению типа+детали: совпавшая пара матчит один-к-одному, остальные CV/LLM остаются отдельными claims.
- Расширенная нормализация деталей: `front_fender`, `rear_quarter_panel`, `fender_unknown`, `roof`, `rocker_panel`, `pillar` + существующие. Для деталей вне текущего CV-каталога ставится reason `part_not_supported_by_current_cv_model`; CV-модель не заявляется как поддерживающая эти классы.

## 3. Offline benchmark (dev14, одинаковая выборка)

Источники: `eval_results_multimodal/annotations/dev_annotations.json` (14 фото, 12 повреждённых / 2 clean, 15 GT damage units), `eval_results_parts_mapping/results.json`, кэш `p071_live/cache/gemini-3.5-flash-lite/B` (14 файлов). Финальный holdout40/fake разметка не использовались.

| Mode | N images (denom) | TP | FP | TN | FN | Precision | Recall | F1 | FPR | GT damages (denom) | Full match | Full-match recall | Missed | Pred damages | Extra/unmatched | Type acc (matched) | Part acc (matched) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A CV baseline (P0.6) | 14 | 12 | 1 | 1 | 0 | 0.9231 | 1.0 | 0.9600 | 0.5 | 15 | 5 | 0.3333 | 10 | 33 | 18 | 1.0000 | 0.3333 |
| B Gemini 3.5 Flash-Lite (cached, no new calls) | 14 | 11 | 1 | 1 | 0 | 0.9167 | 1.0 | 0.9565 | 0.5 | 15 | 12 | 0.8000 | 3 | 26 | 12 | 0.9286 | 0.9286 |
| F Evidence Fusion (all claims) | 14 | 11 | 1 | 1 | 0 | 0.9167 | 1.0 | 0.9565 | 0.5 | 15 | 6 | 0.4000 | 9 | 38 | 23 | 1.0000 | 0.4000 |
| F confirmed+probable | 14 | 4 | 0 | 2 | 7 | 1.0000 | 0.3636 | 0.5333 | 0.0 | 15 | 4 | 0.2667 | 11 | 6 | 0 | 0.8333 | 0.8333 |
| F confirmed only | 14 | 4 | 0 | 2 | 7 | 1.0000 | 0.3636 | 0.5333 | 0.0 | 15 | 4 | 0.2667 | 11 | 6 | 0 | 0.8333 | 0.8333 |

### P0.8-специфичные метрики (F_all_claims, denominator=38 claims)

- status counts: `uncertain=32`, `confirmed=6`, `probable=0`, `rejected=0`.
- conflicts: 15/38. needs_review: 32/38.
- repair eligibility: `eligible_for_preliminary_estimate=6`, `requires_user_confirmation=32`, `excluded_from_auto_estimate=0`.
- provenance composition: `cv+llm=21`, `cv_only=12`, `llm_only=5`.
- accepted subset (confirmed+probable): predicted=6, extra=0, GT full match=4/15 (recall 0.2667), precision proxy (matched/predicted)=4/6=0.6667 (см. JSON).

## 4. Интерпретация (честно)

- **F_all** не улучшил F1/precision по сравнению с B и увеличил шум (38 claims vs 26 у B) — потому что сохраняет CV-only и LLM-only как отдельные uncertain claims (по правилам безопасности). Это ожидаемый tradeoff.
- **F_confirmed_only** стал безопаснее для стоимости (0 FP на image-level, 0 extra, только 6 claims, все с CV+LLM согласованием) но **резко уронил recall** (FN 7/11 damaged images на image-level, full match 4/15). Это означает: автоматический расчёт можно доверять только узкому подмножеству, остальное требует подтверждения.
- B (Flash-Lite) остаётся лучшим по full-match на dev14 (12/15), но это dev14 и кэшированный ответ; независимая финальная оценка не выполнена.
- Результат **не показывает готовность к production**.

## 5. Производительность (offline, без сети/моделей)

Измерение `python tracemalloc` на 14 dev images, 200 прогонов (2800 fusion calls):
- 1.77 ms / image, 24.78 ms / 14 images run.
- peak tracemalloc 0.033 MB, current 0.008 MB.
- Новые модели не загружались, сетевых вызовов не было.

## 6. Тесты

Добавлен `test_evidence_fusion.py` (15 тестов): полное согласие, конфликт типа, конфликт детали, CV-only, LLM-only, дубликаты, несколько повреждений одной детали, отсутствие координат LLM-only, неизвестная/неподдерживаемая CV деталь (fender), недоступный LLM, невалидный cache/ошибка, плохое фото, детерминизм, отсутствие использования fake GT.

Полный прогон: `.\.venv\Scripts\python.exe -m pytest -q` → **115 passed in 11.89s** (100 до P0.8 + 15 новых).

## 7. Артефакты

- Код: `python-backend/evidence_fusion.py`
- Benchmark: `python-backend/scripts/run_p08_offline.py`
- Результаты: `python-backend/eval_results_multimodal/p08_offline/results.json`, `summary.json`, `examples.json`
- Тесты: `python-backend/test_evidence_fusion.py`

## 8. Ограничения

- dev14 — маленькая dev-выборка (2 clean), не независимая финальная оценка; FPR нестабилен.
- B использует только 14 кэшированных ответов Gemini 3.5 Flash-Lite mode B; режимы C/D/E live не запускались.
- F не калибрует вероятности; confirmed/probable — эвристические статусы с reason codes.
- Текущая CV parts-модель не поддерживает fender/quarter panel/roof/rocker/pillar; семантические LLM-упоминания помечаются, но не подтверждаются CV.
- Старый final40 не использовался; fake annotation изолирован.
- Стоимость ремонта не считается. Production не менялся.
- Лицензии моделей (AGPL/CarDD upstream) требуют отдельной юрпроверки перед коммерцией.
