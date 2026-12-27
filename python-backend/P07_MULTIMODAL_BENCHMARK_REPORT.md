# AvtoBot AI — P0.7 Multimodal AI Benchmark (Vision LLM)

Исследовательский этап P0.7. Production не изменялся, ветки/commit/push и
облачный деплой не выполнялись, платные сервисы и биллинг не подключались,
тяжёлые локальные LLM не устанавливались, модели не обучались, расчёт
стоимости ремонта не реализовывался, стандартный детектор приложения не
менялся. Бюджет: 0 рублей.

## 0. Краткий итог и честный статус

Сделано:

- Проведено актуальное исследование бесплатного Vision LLM inference
  (Google AI Studio/Gemini, OpenRouter, Hugging Face, Mistral/Pixtral,
  Qwen VL/Alibaba, Gemma 4, Groq) на дату **2026-12-26** с фиксацией
  источников и ограничений.
- Реализован сменяемый адаптер `VisionLLMProvider` с двумя реальными
  провайдерами (Gemini API, OpenRouter), офлайн-mock для проверки
  инфраструктуры, Pydantic-схемами, retry, rate limiting, timeout,
  учётом запросов/токенов, контролем размера изображений и запретом
  платных моделей/автоматического fallback.
- Реализованы промпты и режимы A–E, защита от галлюцинаций/provenance,
  метрики, CLI-запуск и 40-фото финальный holdout-манифест с шаблоном
  ручной разметки.
- На реальных 14 dev-фото выполнен **режим A** (существующий CV pipeline:
  Fusion C + Car Parts + Damage-to-Part Mapping) и посчитаны реальные
  метрики. Добавлены 18 новых автотестов; всего **96 passed**
  (78 существующих сохранены).

Важное ограничение:

- **Живой прогон Vision LLM (режимы B–E) не выполнен**, потому что не был
  предоставлен новый бесплатный API-ключ. В окружении присутствовали старые
  переменные ключей (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`), но их значения
  **не использовались** (они потенциально скомпрометированы/устарели).
  Адаптер принимает только новые переменные с префиксом `P07_*` и
  отказывается работать со старыми именами и совпадающими значениями.
- Поэтому **нельзя заявлять**, что Vision LLM улучшает качество: реальных
  результатов B–E на фотографиях пока нет. Всё, что относится к B–E ниже, —
  это готовая инфраструктура, правила и офлайн self-test (не качество модели).
- Финальная выборка 40 фото зарезервирована и отделена от dev14, но её
  ручная разметка ещё не выполнена (шаблон помечен
  `pending_manual_annotation`); метрики на ней не считаются и CLI это
  блокирует. Ответы моделей как эталон не использовались.

## 1. Исследование доступных бесплатных Vision LLM (2026-12-26)

Источники и сырой снимок сохранены в
`eval_results_multimodal/provider_research.json`
(скрипт `scripts/probe_p07_providers.py`, ключи не использовались).
Основные источники: официальные страницы документации Google AI
Studio/Gemini API (pricing, rate-limits, available-regions, models,
structured-output, image-understanding), OpenRouter (limits, structured
outputs, image inputs, free router, публичный `GET /api/v1/models`),
Hugging Face Inference Providers pricing, Mistral pricing/API docs,
Alibaba Cloud Model Studio free quota, Groq rate-limits.

### 1.1 Сравнительная таблица провайдеров и семейств моделей

| Провайдер / семейство | Бесплатный inference подтверждён? | Изображения | Structured output / JSON Schema | Лимиты (актуальные на 2026-12-26) | Регион / доступность | Вывод для P0.7 |
|---|---|---|---|---|---|---|
| **Google AI Studio / Gemini API**: Gemini 3.8 Flash, 3.6 Flash, 3.5 Flash-Lite, 3.1 Flash-Lite, 2.5 Flash-Lite (legacy limited), Gemma 4 | **Да** для перечисленных: официальная pricing-страница помечает Free Tier «Free of charge». Gemini 4 Carbon/Neon — **нет** на Free tier | Да (PNG/JPEG/WEBP/HEIC/HEIF; inline до 20MB; несколько изображений) | Да, JSON Schema structured output. Поддерживается подмножество JSON Schema; `minLength/maxLength` и т.п. могут игнорироваться сервером — обязательна Pydantic-валидация | Точные RPM/TPM/RPD для free tier теперь показываются per-project в AI Studio (`aistudio.google.com/rate-limit`), в docs фиксированных чисел для этих моделей нет; лимиты не гарантированы, RPD сбрасывается в полночь PT. Free tier данные используются для улучшения продуктов Google | Список стран включает Нидерланды и др., **России в списке нет**. Egress текущей проверки — NL (проверено отдельно 2026-12-26). Нужен аккаунт/ключ в поддерживаемом регионе | **Допустим с новым бесплатным ключом** `P07_GEMINI_API_KEY`, без billing. Приоритет: `gemini-3.5-flash-lite` (стабильная, free of charge) или `gemini-3.8-flash` |
| **OpenRouter**: Gemma 4, Nemotron 3.5 Super VL, Particle-1, free router | **Да**: публичный `/api/v1/models` показывает `:free` с `prompt=0`, `completion=0`; free variants/router описаны в docs. Снимок: всего 493 модели, 18 free, 6 free image→text Vision LLM | Да (base64 data URL; список поддерживаемых free vision моделей ниже) | Зависит от endpoint: `response_format` json_schema (`strict`) поддерживается; флаг `structured_outputs` есть у Particle-1, Nemotron 3.5 Super VL, `openrouter/free`; у Gemma 4 free в снимке есть `response_format`, но **нет** `structured_outputs` | Free-модели: **20 RPM и 50 RPD** при сумме покупок < $10 за всё время; 20 RPM/1000 RPD при ≥ $10. 14 dev-фото × 4 режима = до 56 запросов → **превышает 50 RPD**, нужно делить на дни или брать меньше фото/режимов. Предупреждение docs: fallback-массив с платными моделями тарифицируется | Публичный endpoint доступен (HTTP 200 без ключа); проверять ToS/регион аккаунта | **Допустим с новым бесплатным ключом** `P07_OPENROUTER_API_KEY`, без покупки кредитов. Для структурированного вывода лучше `nvidia/nemotron-3.5-super-vl:free` или `openrouter/free`; `openrouter/free` возвращает случайную free-модель — фиксировать `model_returned` |
| **Qwen VL** (Qwen3-VL / Qwen2.5-VL) | **Нет надёжного постоянного бесплатного tier**. На OpenRouter Qwen VL только платные. У Alibaba Cloud Model Studio есть new-user free quota только в Singapore, 90 дней, обычно 1M токенов на модель; **Free Quota Only по умолчанию выключен** → после исчерпания автоматически включается pay-as-you-go и возможны списания | Да (у платных Qwen VL) | Да в API, но live не проверялось | 90 дней / Singapore / 1M токенов на модель; риск авто-биллинга при невключённом Free Quota Only | Требует Alibaba Cloud аккаунт и Singapore region | **Исключено** для бюджета 0 ₽ без явной настройки Free Quota Only и согласия пользователя; текущий `P07`-ключ не нужен |
| **Mistral / Pixtral** (Pixtral Large/12B, Mistral Large/Small) | **Нет**: API pricing — pay-as-you-go за токены (Pixtral Large на OpenRouter $2/$6 за 1M). Mistral Vibe Free — это чат-интерфейс, не API-ключ | Да (Chat Completions image_url; Pixtral max 1024×1024) | Да, custom `json_schema` structured output | Платно за токены | API endpoint доступен (401 без ключа) | **Исключено** (платно) |
| **Gemma multimodal** (Gemma 4) | **Да**: Google AI Studio pricing — Gemma 4 «Free of charge»; OpenRouter `google/gemma-4-26b-a4b-it:free`, `google/gemma-4-31b-it:free` — $0 | Да (image/text/video на OpenRouter) | На OpenRouter free-вариантах в снимке `response_format` есть, `structured_outputs` не указан → строгий JSON Schema может не гарантироваться; Pydantic-валидация обязательна | Free через Gemini API — лимиты в AI Studio; через OpenRouter — общие free limits 20 RPM/50 RPD | Как у Gemini API / OpenRouter | **Допустим**, но для первого живого теста лучше модели с явным `structured_outputs`; Gemma 4 можно проверить отдельно как второй кандидат |
| **Hugging Face Inference Providers** | **Нет**: по pricing docs Free Users получают **0** месячных кредитов; нужна покупка кредитов или PRO ($2/мес) | Зависит от модели | Зависит от модели | Нет бесплатного лимита для free-аккаунтов по текущему pricing | Router доступен (200), inference требует токен | **Исключено** (не бесплатно) |
| **Groq** | **Нет подходящей бесплатной vision-модели**: в текущей таблице Free Plan limits только текст/аудио модели; vision-моделей нет | — | — | Free Plan лимиты зависят от модели, см. console | Endpoint 401/403 без ключа | **Исключено** в текущем снимке |

### 1.2 OpenRouter: снимок бесплатных image→text моделей (2026-12-26)

Публичный `GET /api/v1/models`, отфильтровано: `prompt=0`, `completion=0`,
вход содержит `image`, выход строго `text`:

| Model ID | Context | Вход | `structured_outputs` | `response_format` |
|---|---:|---|---|---|
| `particle-ai/particle-1:free` | 1 048 576 | text, image | да | да |
| `nvidia/nemotron-3.5-super-vl:free` | 1 000 000 | text, image, video | да | да |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | 256 000 | text, audio, image, video | нет | нет |
| `google/gemma-4-26b-a4b-it:free` | 262 144 | image, text, video | нет | да |
| `google/gemma-4-31b-it:free` | 262 144 | image, text, video | нет | да |
| `openrouter/free` | 200 000 | text, image | да | да |

Платные Qwen/Pixtral в том же снимке: `qwen/qwen3-vl-8b-instruct`,
`qwen/qwen3-vl-30b-a3b-instruct`, `qwen/qwen3-vl-235b-a22b-instruct`,
`qwen/qwen2.5-vl-72b-instruct`, `mistralai/pixtral-large-2502` — все с
ненулевой ценой. Они не входят в allowlist адаптера.

### 1.3 Проверка из текущего окружения (без ключей)

- Сетевые GET-проверки без ключей: OpenRouter `200`, Hugging Face router
  `200`, Gemini API `403` (permission denied), Mistral `401`, Groq `403`,
  Alibaba DashScope `401`. Это подтверждает только сетевую достижимость
  endpoint'ов, не доступ к inference.
- В окружении есть старые переменные `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`;
  их значения не читались в артефакты и не использовались. Переменных
  `P07_*` нет. Живой inference не запускался.
- Текущий egress-регион проверки — Нидерланды (NL); это поддерживаемый регион
  Gemini, но Россия в официальном списке available-regions отсутствует.
  Пользователю нужно проверять регион своего аккаунта/ключа.

## 2. Multimodal Adapter (`vision_llm_providers.py`)

Реализован сменяемый интерфейс `VisionLLMProvider` (базовый класс с общим
`generate_structured`), не привязанный к одному провайдеру:

- **Провайдеры**: `GeminiVisionProvider` (Google AI Studio, `generateContent`
  с `responseMimeType=application/json` и `responseJsonSchema`),
  `OpenRouterVisionProvider` (Chat Completions, `response_format` json_schema
  strict, `provider.require_parameters=true`), `OfflineMockProvider`
  (только для проверки инфраструктуры, `is_mock=true`).
- **Model ID / provider**: фиксируются в `ProviderCallResult`, `run_meta`,
  accounting; для OpenRouter router сохраняется фактический
  `model_returned` и предупреждение `routed_model:*`.
- **Structured output + Pydantic**: строгий JSON, `json.loads`, затем
  `response_model.model_validate`; `extra="forbid"`; ошибки
  `invalid_json` / `schema_validation_error` учитываются отдельно. Валидный
  JSON сам по себе не считается валидным ответом.
- **Timeout**: настраиваемый (по умолчанию 60 с, допустимо 1–300 с).
- **Retry с ограничением**: `max_retries` 0–5 (по умолчанию 2, т.е. максимум
  3 попытки). Повторяются timeout/connection/429/5xx/invalid_json; ошибки
  авторизации/региона/модели/400 и schema validation не повторяются.
- **Rate limiting**: локальный `RateLimiter` с минимальным интервалом между
  запросами (по умолчанию 6.5 с для Gemini и 3.2 с для OpenRouter;
  настраивается); учитываются `429`, `Retry-After` и backoff.
- **Недоступность модели**: ошибки классифицируются
  (`auth_or_region_denied`, `model_or_endpoint_not_found`, `bad_request`,
  `rate_limited`, `server_error`, `timeout`, `connection_error`,
  `blocked`, `empty_response`, `invalid_json`, `schema_validation_error`);
  CLI останавливает режим после невосстановимой ошибки, ничего не выдумывает.
- **Учёт запросов**: `RequestAccounting` считает attempts, successful/failed
  calls, retries, 429/backoff ожидания, JSON/schema успехи и ошибки,
  prompt/completion/total tokens (если API их вернул), изображения/байты,
  latency, ошибки и возвращённые модели. Ключи и секреты не логируются.
- **Контроль размера изображения**: `prepare_image` (Pillow: EXIF-поворот,
  RGB, resize до max side 1024, JPEG-компрессия до max bytes 1.5 MB),
  `prepare_crop` (bbox + margin, min box, upscale мелких кропов, max side
  768, max bytes 1.2 MB), ограничение числа изображений на запрос (по
  умолчанию 5) и повторная проверка лимитов провайдером.
- **Запрет платных моделей и fallback**: allowlist только проверенных
  бесплатных моделей; неизвестная/платная модель → `PaidModelNotAllowedError`;
  в OpenRouter не передаётся массив `models`/платных fallback; Gemini 4
  Carbon/Neon, Qwen VL, Pixtral отклоняются. Автоматического переключения
  модели нет — только retry того же model ID.
- **Политика ключей**: `resolve_api_key` принимает только переменные с
  префиксом `P07_`; отклоняет legacy-имена (`GEMINI_API_KEY`,
  `OPENROUTER_API_KEY`, `HF_TOKEN` и др.) и отклоняет значение, совпадающее
  со старым env.

## 3. Структурированное распознавание

Схема `VisionAnalysis` (`vision_llm_schemas.py`) требует:

- качество изображения (`good/limited/insufficient`), достаточность фото,
  причины недостаточности, необходимость доп. ракурсов и их список;
- общий ракурс (`vehicle_view`) без угадывания марки/модели/стороны;
- видимые детали (`part_name`, `visibility`, `evidence`);
- наличие повреждений (`yes/no/uncertain`);
- повреждения: тип (`scratch`, `dent`, `crack`, `glass_shatter`,
  `lamp_broken`, `tire_flat`, `breakage`, `crushed`, `paint_damage`,
  `unknown`), деталь, приблизительная 2D-локализация в кадре, видимая
  степень, субъективная certainty, evidence, вероятность артефакта
  (блик/отражение/тень/перекрытие);
- артефакты, общий уровень неопределённости и причины, ограничения, заметки.

Валидаторы отклоняют противоречия (`yes` без повреждений, `no` с
повреждениями, `additional_views_recommended=true` без списка ракурсов,
`insufficient` при `photo_sufficient=true`, лишние поля). Полей стоимости
ремонта и скрытых повреждений в схеме нет.

Промпт (`vision_prompts.py`) явно запрещает: определять скрытые
повреждения, придумывать марку/модель/сторону, считать стоимость ремонта;
требует отличать блики/отражения/тени, сообщать о недостаточности фото,
использовать `uncertain` при сомнении и возвращать только строгий JSON.
`certainty`/`visible_severity` — субъективные категории, **не
откалиброванные вероятности**.

Режим B защищён на уровне кода: `build_analysis_prompt("B", cv_context=...)`
выбрасывает исключение; runner не кладёт CV-контекст в metadata/prompt
режима B. Тест проверяет отсутствие CV-полей в промпте B.

## 4. Тестовая выборка

### 4.1 Development set (14 фото)

`eval_results_multimodal/annotations/dev_annotations.json` — ручная
конвертация существующей P0.6 разметки (`manual_annotations.json`) в
benchmark-поля: 14 фото, 12 с повреждениями, 2 чистых, 15 размеченных
повреждений. Ответы моделей как эталон не использовались. Теги сложности:
`close_up` (8), `multiple_damages` (3), `fender_absent_from_cv_classes` (2),
`parts_model_zero_parts` (2), `strong_reflections` (1), `part_junction`,
`seam_junction`, `glass_dominant`, `rear_three_quarter` (2),
`dataset_label_disagrees_with_visible_evidence` (1), `clean_vehicle` (2) и др.
Это маленькая выборка, разметка не исчерпывающая и не mask/bbox GT.

### 4.2 Final holdout (40 фото, отдельно от dev14)

`eval_results_multimodal/annotations/final_holdout_manifest.json` —
детерминированный отбор 40 фото из существующих 113, без пересечения с
dev14: 24 независимых (по 4 из 6 категорий DrBimmer после исключения dev)
+ 16 existing (6 чистых/intact, 3 scratch, 2 dent, 2 crack, 1 glass, 1 lamp,
1 tire_flat). Покрываются целые авто, царапины, вмятины, трещины,
стёкла/фары, несколько повреждений, крупные планы и сложные ракурсы
(человек-аннотатор должен дополнительно отметить блики/отражения).

**Статус разметки: `pending_manual_annotation`.**
`final_holdout_annotations_TEMPLATE.json` намеренно пустой (без ответов CV
или LLM) и содержит только структуру для ручного заполнения. Скрипт
`run_multimodal_benchmark.py --split final` возвращает код 3 и не считает
метрики, пока все фото не получат `annotation_status="manually_verified"`,
а `_meta.status` — `"manually_verified"`.
Промпты на финальной выборке не настраивались.

## 5. Сравнение подходов A–E

| Режим | Что подаётся | Статус | Результаты |
|---|---|---|---|
| **A. Только CV pipeline** | Оригинал через существующий Fusion C + Car Parts + Mapping (сохранённые результаты P0.6) | **Выполнено реально на dev14** | См. 5.1 |
| **B. Только Vision LLM** | Только оригинальное фото, без CV | **Не выполнено: нет нового бесплатного ключа** | Инфраструктура готова; live-метрик нет |
| **C. VLM + оригинал + CV JSON** | Фото + санитизированный CV JSON (findings, parts, mappings; scores помечены uncalibrated) | **Не выполнено: нет ключа** | Инфраструктура готова; live-метрик нет |
| **D. VLM + оригинал + CV JSON + кропы** | То же + до 4 кропов вокруг CV bbox (метки `cv_finding_*_crop`) | **Не выполнено: нет ключа** | Инфраструктура готова; live-метрик нет |
| **E. VLM-проверяющий для неоднозначных** | Только кандидаты с неоднозначным/неподтверждённым mapping + кропы; оригинал | **Не выполнено: нет ключа** | Инфраструктура готова; live-метрик нет |

Режим E: кандидатом считается CV finding со статусом mapping
`ambiguous`/`unassigned`, либо `mapping_confidence < 0.55`, либо причинами
`bbox_only`, `damage_spans_multiple_parts`, `part_mask_overlap_suspect`,
`weak_overlap_needs_review`. На dev14 под это правило подпадают **13 из 14
фото и все 33 CV finding** (единственное фото без кандидатов —
`drbimmer_R_Normal_RN_101` с 0 находок): у Fusion C нет масок и нет
`confirmed`-привязок. Это ограничение текущего CV: режим E пока не даёт
большой экономии вызовов; с масками/подтверждёнными привязками (например,
Fusion D) триггеров может быть меньше.

### 5.1 Реальные результаты режима A на dev14 (существующий CV pipeline)

Файлы: `eval_results_multimodal/baseline/dev_cv_pipeline/mode_A.json`,
`summary.json`; сводка — `eval_results_multimodal/summary.json/.md`.

| Метрика (dev14) | Значение |
|---|---:|
| Фото всего / валидных | 14 / 14 |
| Image-level TP / FP / TN / FN | 12 / 1 / 1 / 0 |
| Image-level precision / recall / F1 | 0.9231 / 1.0000 / 0.9600 |
| Image-level false-positive rate (FP/(FP+TN)) | 1/2 = 0.5000 (маленькая выборка: 2 чистых фото) |
| Размеченных повреждений GT | 15 |
| Full match (тип + деталь) | 5/15 = 0.3333 |
| Type-any match (любая детекция с допустимым типом) | 15/15 = 1.0 (осторожно: 33 предсказания на 15 GT, recall завышен лишними детекциями) |
| Part-any match (любая детекция с деталью из expected groups) | 6/15 = 0.4000 (согласуется с P0.6 primary-part 40%) |
| Пропущено GT-повреждений без full match | 10 |
| Всего предсказаний CV | 33 |
| Сопоставлено предсказаний (greedy) | 15 |
| Лишних/несопоставленных предсказаний | 18 |
| Предсказаний на чистых фото | 1 |
| Mappings, требующих ручной проверки | 33 / 33 |
| Обработка неопределённости | CV не выдаёт калиброванную неопределённость; есть только `needs_review` |
| Валидность JSON | не применимо (CV) |
| Latency (сохранённый Fusion C + Car Parts + Mapping) avg / median / p95 | 12 742 / 11 596 / 16 346 мс |
| API-запросы / токены | 0 / не применимо |

Per-image реальные результаты A (из `summary.md`):

| Фото | GT | CV pred | CV n | GT n | full | type | part | extra | Статусы mapping |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| adqval_vehide_02012020_103156image673083 | да | да | 3 | 1 | 0 | 1 | 0 | 2 | probable 3 |
| adqval_vehide_06012020_092915image418111 | да | да | 1 | 1 | 0 | 1 | 0 | 0 | probable 1 |
| adqval_vehide_14012020_161902image417059 | да | да | 3 | 1 | 0 | 1 | 0 | 2 | probable 2, ambiguous 1 |
| adqval_vehide_17012020_110057image668422 | да | да | 1 | 1 | 0 | 1 | 0 | 0 | ambiguous 1 |
| adqval_vehide_31012020_083907image520779 | да | да | 3 | 1 | 0 | 1 | 0 | 2 | unassigned 3 |
| drbimmer_F_Normal_FN_101 | нет | да | 1 | 0 | 0 | 0 | 0 | 1 | probable 1 |
| drbimmer_R_Normal_RN_101 | нет | нет | 0 | 0 | 0 | 0 | 0 | 0 | — |
| hard_existing_damage_01009 | да | да | 6 | 2 | 0 | 2 | 0 | 4 | unassigned 4, ambiguous 2 |
| ind_FB_1 | да | да | 3 | 2 | 2 | 2 | 2 | 1 | probable 3 |
| ind_FC_1 | да | да | 3 | 2 | 1 | 2 | 1 | 1 | probable 3 |
| ind_RB_1 | да | да | 2 | 1 | 0 | 1 | 1 | 1 | probable 1, ambiguous 1 |
| ind_RC_1 | да | да | 3 | 1 | 1 | 1 | 1 | 2 | probable 2, unassigned 1 |
| vehide_02012020_135519image932094 | да | да | 3 | 1 | 1 | 1 | 1 | 2 | probable 2, ambiguous 1 |
| vehide_27102020_150009image94508 | да | да | 1 | 1 | 0 | 1 | 0 | 0 | ambiguous 1 |

### 5.2 Результаты B–E

**Реальных результатов моделей B–E нет**: живой запуск не выполнялся без
нового бесплатного ключа. Мы не подставляем сюда mock-числа как качество.
После получения ключа runner автоматически посчитает для каждой модели и
режима: image-level precision/recall/F1/FPR, type/part/full-метрики,
пропущенные и лишние повреждения, обработку неопределённости, valid JSON
rate, valid schema rate, latency, API requests/retries, токены, а также
anchoring-анализ C/D vs B.

### 5.3 Офлайн self-test инфраструктуры (НЕ качество модели)

Мок-провайдер `mock-offline-v1` (детерминированный, без сети):
в режиме B возвращает `uncertain` без CV; в C/D копирует CV; в E возвращает
`uncertain`. Результаты (`eval_results_multimodal/self_test/...`):
14/14 валидных Pydantic-ответов во всех режимах; B — 0 положительных
решений; C/D — метрики совпадают с CV по построению (P/R/F1 0.923/1.0/0.96);
E — 13 API-вызовов, 1 фото пропущено (нет кандидатов), 33 кандидата.
Anchoring-детектор на моке показывает рост согласия с
неподтверждёнными CV finding'ами с 0 (B) до 1.0 (C/D) — это проверка
формулы на синтетике, а не доказательство поведения реальной LLM. Эти числа
нельзя цитировать как качество Vision LLM.

## 6. Примеры ошибок режима A (реальные фото)

1. **Ложноположительное на чистом авто** —
   `drbimmer_F_Normal_FN_101`: GT «без повреждений», CV нашёл
   `scratch` на `hood` (`probable`, confidence 0.774, bbox-only). Это дало
   единственный FP и FPR 0.5 на двух чистых фото dev14.
2. **Неверная деталь на крупном плане** —
   `adqval_vehide_06012020_092915image418111`: GT царапина на крыле/двери
   (`front_door`/`front_bumper`), CV: `scratch → back_bumper` (`probable`).
   Крыла (`fender`) в классах модели деталей нет; крупный план двери/крыла
   модель деталей не распознала как нужную деталь.
3. **Крупный план с бликами/отражениями** —
   `adqval_vehide_31012020_083907image520779`: GT вмятина/царапина на
   передней двери; CV нашёл 3 повреждения, но все 3 получили статус
   `unassigned` (0 распознанных деталей). Ручная пометка: сильные
   отражения/люди на двери.
4. **Сложный стык и разбитая фара** — `hard_existing_damage_01009`:
   2 GT-повреждения (разбитая фара + погнутый капот, бампер), CV дал 6
   детекций; ни одна не дала full match, 4 `unassigned` и 2 `ambiguous`
   (ошибочные `back_glass` и `back_right_door`). Часть деталей на крупном
   плане не распознана.
5. **Стекло привязано не к той детали** —
   `vehide_27102020_150009image94508`: GT разбитое заднее стекло / зона
   крышки багажника; CV `glass_shatter → back_bumper` (`ambiguous`) при
   том, что модель деталей нашла только бампер.
6. **Успешные примеры, чтобы не быть односторонними** —
   `ind_FB_1`: 2/2 GT full match (`crack → front_bumper`, плюс лишняя
   третья детекция); `ind_FC_1`: 1/2 full match (`dent → hood`), второе
   повреждение бампера не подтверждено, 1 лишняя детекция; `ind_RC_1`:
   1/1 full match (`dent → back_bumper`), но +2 лишних предсказания.

## 7. Защита от галлюцинаций и provenance

Модуль `multimodal_guard.py` реализует экспериментальные правила
сопоставления CV и Vision LLM:

- `agreed_exact_type` / `agreed_compatible_type` /
  `agreed_but_llm_uncertain` / `agreed_type_only_part_unknown` — согласие по
  типу и совместимой детали (с нормализацией RU/EN названий и группировкой
  side-вариантов; сторона по позиции не угадывается);
- `conflicting_damage_type_same_part`, `conflict_presence_*` — конфликты;
- `cv_only_unconfirmed_by_llm`, `cv_only_llm_uncertain_or_insufficient` —
  найдено только CV; **CV-находки никогда не удаляются автоматически**
  (`cv_findings_removed: []`, `cv_findings_retained`);
- `llm_only_not_found_by_cv`, `llm_only_uncertain`,
  `llm_only_possible_artifact` — найдено только LLM (возможный пропуск CV
  или галлюцинация/артефакт — без преждевременных выводов);
- неопределённые результаты и `needs_additional_photo` при недостаточном
  фото/рекомендации доп. ракурсов;
- у каждой связи сохраняется `provenance` обеих сторон (CV pipeline +
  provider/model/mode у LLM); во всех результатах
  `is_calibrated_probability=false` и предупреждения
  `agreement_between_models_is_not_proof_of_correctness`,
  `cv_findings_are_never_auto_removed`.
- Для режима E `apply_verification_verdicts` присоединяет вердикты
  (`supported/not_supported/conflicting/uncertain/insufficient_evidence`) к
  CV-кандидатам, фиксирует пропущенные/лишние вердикты и тоже ничего не
  удаляет; вердикты — не ground truth.

Проверка «соглашается ли LLM с ошибочными детекциями CV»:
`analyze_cv_anchoring` делит CV-находки на подтверждённые и не
подтверждённые маленькой ручной разметкой dev (последнее ≠ доказанный FP) и
считает долю согласия LLM с ними в B, C, D, а для E — долю `supported` на
неподтверждённых кандидатах и `not_supported` на подтверждённых. Сравнение
C/D с независимым B показывает `delta_vs_B`. На синтетическом моке формула
проверена тестом; на реальной LLM ещё предстоит проверить после ключа.

## 8. Метрики

- **Image-level**: TP/FP/TN/FN, precision, recall, F1, FPR по наличию
  повреждений относительно ручной разметки. Для VLM ответ `uncertain`
  считается abstention и исключается из бинарных метрик (отдельный счётчик
  `images_uncertain_presence_abstained`), чтобы не превращать
  неопределённость в ложное «нет повреждений».
- **Damage-level**: full match (тип + деталь), type-any/part-any recall
  (осторожно: type-any может завышаться лишними детекциями), точность типа и
  детали среди сопоставленных предсказаний, пропущенные GT-повреждения,
  лишние/несопоставленные предсказания, предсказания на чистых фото.
- **Неопределённость**: доля `damage_present=uncertain`, недостаточных фото,
  рекомендаций доп. ракурсов, уровней uncertainty; отдельно — как часто
  модель помечает сложные dev-фото (теги difficulty) как неопределённые.
- **Валидность**: `valid_json_rate` = успешно распарсенные ответы / attempts;
  `valid_schema_rate` = прошедшие Pydantic / attempts; число failed calls,
  retries, 429/backoff.
- **Стоимость/ресурсы**: latency (avg/median/p95), API calls/attempts,
  prompt/completion/total tokens, если API их вернул (иначе `null`).
- **Локализация**: для VLM не считается — нет подходящей GT-разметки
  bbox/полигонов для LLM; для A приведены только сохранённые P0.5/P0.6
  bbox-метрики, заново не пересчитывались.
- **Confidence/certainty моделей не считаются откалиброванной
  вероятностью**; это прямо помечено в схемах, результатах и предупреждениях.

## 9. Ограничения и риски

- **Живой прогон B–E не выполнен** — нет нового бесплатного ключа; старые
  ключи не использовались. Любые выводы о превосходстве VLM над CV пока
  невозможны.
- **Бесплатные API нестабильны**: условия и лимиты меняются; Gemini free
  лимиты не публикуются фиксированной таблицей и смотрятся в AI Studio;
  free tier Google использует данные для улучшения продуктов; region
  restrictions (России нет в списке Gemini); OpenRouter free — 20 RPM/50 RPD
  при < $10 покупок, 14 фото × 4 режима не влезают в сутки; `openrouter/free`
  недетерминирован; Gemma free на OpenRouter может не поддерживать строгий
  JSON Schema; Qwen free quota с риском авто-биллинга; HF/Mistral/Groq не
  бесплатны для нашей задачи.
- **Маленькая dev-выборка**: 14 фото / 15 повреждений / 2 чистых; разметка
  не исчерпывающая, без масок/bbox GT для LLM; выводы предварительные.
- **Финальный holdout ещё не размечен** (40 фото зарезервированы, шаблон
  пустой; нужны `annotation_status="manually_verified"` у всех фото и
  `_meta.status="manually_verified"`). До ручной разметки финальные метрики
  не считаются.
- **Режим E на текущем CV** триггерится на 13/14 dev-фото (33 кандидата),
  потому что Fusion C bbox-only не даёт `confirmed`; экономия вызовов мала.
- **Риск anchoring**: C/D могут соглашаться с CV; предусмотрен мониторинг,
  но без живого прогона его реальный масштаб неизвестен.
- **Нет локальной тяжёлой LLM**; офлайн-проверка выполнена только моком.
- **Безопасность**: ключи не логируются и не сохраняются; в артефактах
  только имена env-переменных и флаги наличия, без значений.

## 10. Как продолжить после получения нового бесплатного ключа

Не использовать старые ключи и не включать billing. Адаптер принимает только
новые переменные `P07_*`.

### Вариант A: Google AI Studio / Gemini API (регион должен поддерживаться, Россия в списке отсутствует)

1. Открыть https://aistudio.google.com/apikey в поддерживаемом регионе
   (например, NL/EE и т.п.), создать **новый** проект и **новый** API-ключ;
   billing не включать; проверить активные free-tier лимиты в AI Studio.
2. В PowerShell (новая сессия, не в git):
   ```powershell
   $env:P07_GEMINI_API_KEY = "<новый ключ>"
   ```
3. Сначала маленький probe (1 фото, режим B), чтобы убедиться в доступе:
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_multimodal_benchmark.py `
     --provider gemini --model gemini-3.5-flash-lite `
     --modes B --split dev --limit 1 --overwrite --verbose
   ```
4. Затем полный dev-прогон (A уже посчитан; можно B,C,D,E):
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_multimodal_benchmark.py `
     --provider gemini --model gemini-3.5-flash-lite `
     --modes A,B,C,D,E --split dev --verbose
   ```
   Результаты появятся в `eval_results_multimodal/runs/dev/gemini_.../`.
5. Повторить для второй бесплатной модели (например, `gemini-3.8-flash`)
   для сравнительной таблицы. Не запускать платные модели; адаптер их
   отклонит.

### Вариант B: OpenRouter (только free-модели, без покупки кредитов)

1. Открыть https://openrouter.ai/settings/keys, создать **новый** ключ;
   кредиты не покупать (иначе вырастет лимит, но это уже не 0-бюджет).
2. В PowerShell:
   ```powershell
   $env:P07_OPENROUTER_API_KEY = "<новый ключ>"
   ```
3. Рекомендуемый первый кандидат с `structured_outputs`:
   `nvidia/nemotron-3.5-super-vl:free`; альтернативы:
   `particle-ai/particle-1:free`, `openrouter/free`, затем можно проверить
   `google/gemma-4-31b-it:free` (возможна ошибка strict schema).
4. Из-за лимита 50 запросов/сутки запускать режимы частями (например, сегодня
   B+C на 14 фото = 28 запросов, завтра D, затем E) или уменьшить `--limit`:
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_multimodal_benchmark.py `
     --provider openrouter --model nvidia/nemotron-3.5-super-vl:free `
     --modes B,C --split dev --verbose
   ```
5. Не добавлять платные модели в fallback; адаптер не передаёт `models` и
   отклоняет платные ID.

После живых запусков: `summary.json` каждого запуска уже содержит метрики и
anchoring-анализ; общую сводку можно пересобрать
`scripts/summarize_multimodal.py` (она подхватит `runs/*/*/summary.json`).
Финальную выборку (`--split final`) запускать только после ручного
заполнения `eval_results_multimodal/annotations/final_holdout_annotations_TEMPLATE.json`
прямо по этому пути: у всех фото `annotation_status="manually_verified"` и у
`_meta.status="manually_verified"`, не подглядывая в ответы моделей при
разметке (файл читается по фиксированному пути).

## 11. Автоматические тесты

`python -m pytest -q`: **96 passed** = 78 существующих тестов без изменений
+ 18 новых в `test_multimodal_adapter.py`.

Покрыто новыми тестами:

- Pydantic-схемы VisionAnalysis/VerificationResult, противоречия, запрет
  лишних полей и отсутствие `repair_cost`;
- независимость режима B (нельзя передать CV; в промпте нет CV-данных),
  наличие CV в C/D, кропы и метки в D, промпт E;
- подготовка изображений: resize/лимит байтов/кроп/ошибки/лимиты провайдера;
- политика ключей: отказ legacy env имён, отсутствие P07, отказ при
  совпадении со старым значением;
- allowlist бесплатных моделей, отказ платных (Gemini 4 Carbon, Qwen VL,
  неизвестная `:free`), отсутствие fallback-модели и ограниченные retry;
- Gemini payload/парсинг/usage/accounting; OpenRouter payload json_schema,
  `require_parameters`, retry после 429, парсинг usage/returned model;
- invalid JSON retry vs schema failure без retry, timeout retry, rate limiter
  с fake clock, лимиты изображений;
- офлайн mock (B uncertain, C копирует CV, пометка mock);
- guard: согласие, конфликт, cv-only, llm-only, provenance, CV не удаляется,
  предупреждения; нормализация RU/EN деталей и типов; режим E и недостающие
  вердикты;
- реальные метрики mode A на dev14; скоринг; финальный holdout отделён и
  блокирует метрики до ручной разметки; CLI-прогон mock A–E и защита от
  перезаписи; проверка anchoring-детектора на синтетике.

## 12. Рекомендации по гибридной архитектуре (без заявления об улучшении)

Пока реальные B–E не подтверждены, рекомендации носят характер плана
проверки, а не доказанного улучшения:

1. **Оставить специализированный CV основным детектором** для локализации
   (bbox/маски), скорости CPU и детерминированности; стандартный детектор по
   умолчанию не менять.
2. **Vision LLM — дополнительный слой проверки/семантики**, а не замена CV:
   запускать в первую очередь режим E (только неоднозначные/неподтверждённые
   кандидаты) и/или независимый режим B для кросс-проверки; C/D использовать
   как исследовательские, следя за anchoring.
3. **Не удалять CV-находки автоматически** по мнению LLM; хранить
   provenance, показывать пользователю статусы «согласовано / конфликт /
   только CV / только LLM / неопределённо / нужны доп. фото» и отправлять
   конфликты на ручную проверку.
4. **Не считать согласие двух моделей доказательством** и не показывать
   certainty/confidence LLM как вероятность; не заявлять улучшение recall/
   precision без сравнения на независимой финальной выборке.
5. **Сначала получить новый бесплатный ключ и прогнать dev B–E** (с
   независимым B), проверить valid JSON/schema rate, anchoring, latency и
   лимиты; только потом ручная разметка 40 final-фото и финальное сравнение
   без настройки промптов на нём.
6. **Только после подтверждения** рассматривать интеграцию в API за
   флагом, с явными предупреждениями, без скрытых повреждений и без расчёта
   стоимости ремонта (расчёт стоимости — отдельный этап с проверенными
   нормативами).

## 13. Добавленные/изменённые файлы

Новые модули:

- `vision_llm_schemas.py` — Pydantic-схемы структурированного вывода.
- `vision_prompts.py` — системные/пользовательские промпты B–E и
  санитизация CV-контекста.
- `vision_llm_providers.py` — `VisionLLMProvider`, Gemini/OpenRouter/Mock,
  rate limiter, accounting, подготовка изображений/кропов, политика ключей и
  бесплатных моделей.
- `multimodal_guard.py` — сопоставление CV↔LLM, provenance, защита от
  галлюцинаций, кандидаты режима E и применение вердиктов.
- `multimodal_benchmark.py` — режимы A–E, метрики, anchoring-анализ, runner.
- `test_multimodal_adapter.py` — 18 новых тестов.
- `scripts/prepare_p07_dataset.py` — генерация dev-разметки и final holdout
  манифеста/шаблона.
- `scripts/probe_p07_providers.py` — исследование провайдеров без ключей.
- `scripts/run_multimodal_benchmark.py` — CLI запуска.
- `scripts/summarize_multimodal.py` — сборка сводки.
- `eval_results_multimodal/` — `provider_research.json`,
  `annotations/{dev_annotations.json, final_holdout_manifest.json,
  final_holdout_annotations_TEMPLATE.json}`, `baseline/dev_cv_pipeline/`,
  `self_test/dev_mock_mock-offline-v1/`, `summary.json`, `summary.md`.
- `P07_MULTIMODAL_BENCHMARK_REPORT.md`, `P07_LEARNING_JOURNAL.md`.

Существующие модули приложения/детектора/API не изменялись. `README.md`
не изменялся (документация этапа — в отчёте и журнале).
