# AvtoBot AI — P0.6 Car Parts Segmentation & Damage Mapping

Исследовательский прототип распознавания деталей автомобиля и привязки к ним
повреждений. Production не изменялся, облачный деплой не выполнялся, новые
ветки/commit/push не создавались, платные сервисы не подключались, PyTorch /
CUDA / Ultralytics не устанавливались. Inference — CPU-only через ONNX Runtime.
`repair_cost` остаётся `null`; скрытые повреждения не оцениваются.

## 1. Завершение P0.5

- Рекомендуемая экспериментальная стратегия Fusion Engine переключена на
  **C (INT8 + FP16w)** через `default_fusion_config()`; остальные стратегии
  A–F сохранены и выбираются `AVTOBOT_FUSION_STRATEGY`.
- Стандартный детектор приложения не изменён (без env — `not_configured`).
- Зафиксировано: превосходство C предварительное (независимый holdout 48
  фото, 16 чистых; на all65 F1 C немного ниже A), на большой независимой
  выборке не подтверждено.

## 2. Модель сегментации деталей: происхождение и проверка

Изучен кандидат
[`tommy33355/damagelens-onnx`](https://huggingface.co/tommy33355/damagelens-onnx)
файл `car_parts_seg.onnx`:

| Параметр | Значение |
|---|---|
| HF revision | `50bcc7ecc01ae2a572a85b8f62c13844e9ff64d1` |
| Размер файла | 11 512 470 байт |
| SHA256 | `aea07464e059d820b2a459ef0a4289bdbaf3ef7eb8da6d3af3a5fe3fda6fb1ad` |
| Архитектура | Ultralytics YOLO11n-seg, ONNX opset 17, dynamic input |
| База весов | `Majorburn/yolov11-carparts-seg` (rev `cff8060c…`) |
| Лицензия | AGPL-3.0 (Ultralytics lineage); исследовательский non-commercial прототип |
| Классы | 23 класса из ONNX metadata `names` |

Реальные тензоры (проверено через `onnxruntime.InferenceSession`):

- вход `images`: float32 `[batch, 3, height, width]`, RGB 0–1, letterbox;
- `output0`: `[batch, 4 + 23 + 32, N]` = xywh + 23 class scores + 32 mask
  coefficients (на 640×480 тесте: `[1, 59, 6300]`);
- `output1`: `[batch, 32, H/4, W/4]` — prototype-маски (на тесте `[1,32,120,160]`);
- metadata `names`: `back_bumper, back_door, back_glass, back_left_door,
  back_left_light, back_light, back_right_door, back_right_light,
  front_bumper, front_door, front_glass, front_left_door, front_left_light,
  front_light, front_right_door, front_right_light, hood, left_mirror,
  object, right_mirror, tailgate, trunk, wheel`;
- README экспорта: модель оптимизирована офлайн ORT_ENABLE_EXTENDED,
  рекомендована загрузка с `ORT_DISABLE_ALL` — так и сделано в
  `PartsDetector`.

Краткий обзор альтернатив (без масштабного исследования): готовых
специализированных ONNX-моделей деталей с лучшими заявленными классами не
найдено — `mitbersh/car-parts-segmentation` (YOLO26-s, 33 класса) и
`Sliverwall/yolo26l_car_parts_seg` содержат только `.pt` (требуют
PyTorch/Ultralytics), `Armandoliv/cars-parts-segmentation-unet-resnet18` —
`.h5`. Выбран `car_parts_seg.onnx` как единственный готовый CPU ONNX с
bbox+mask и 22 автомобильными деталями + `object`. Происхождение и лицензии
зафиксированы отдельно; лицензия не была причиной исключения из сравнения.

## 3. Car Parts Detector (`parts_detector.py`)

- lazy initialization и переиспользование одной `InferenceSession`
  (`threading.Lock`, semaphore на параллельные запуски);
- проверка наличия файла и SHA256; lazy `warmup()`; ошибки
  `model_file_missing`, `model_sha256_mismatch`, `unexpected_model_labels`,
  `preprocess_failed:*`, `inference_failed:*`, `postprocess_failed:*`,
  `unexpected_*`;
- preprocessing: RGB, letterbox с длинной стороной 640 и сторонами кратными
  32 (padding 114), нормализация 0–1;
- decode: `argmax` по 23 классам, confidence threshold (0.25), class-aware
  NMS (IoU 0.45), декодирование 32 prototype-масок через sigmoid, обрезка
  по bbox, удаление padding и resize масок в исходные координаты;
- результат `PartDetection`: `class_id`, `label`, `canonical_id`,
  `name_en`, `name_ru`, `side`, `is_car_part`, `confidence`, `bbox_xyxy`,
  `mask` (bool H×W), `mask_area`.

Нормализованный справочник (`PART_CATALOG`) содержит только реальные 23
класса модели с английскими и русскими названиями. Класс `object` явно
помечен `is_car_part=False` и не участвует в привязке повреждений. Классы не
придумывались: например, крыла (`fender`) в модели нет — это ограничение
честно видно в результатах. **Левая/правая сторона не определяется по
координатам на фото**: `side` берётся только из самого названия класса
модели (`front_left_door` → `left`), у общих классов (`front_door`) —
`unspecified`; тест это фиксирует.

## 4. Damage-to-Part Mapping Engine (`damage_mapper.py`)

Входы: повреждения из Fusion Engine (bbox, при наличии mask, label,
confidence, provenance) и детали из Car Parts Detector (bbox+mask, label,
confidence). Для каждого повреждения считается:

- степень пространственного пересечения (`overlap_ratio`);
- доля маски повреждения внутри маски детали
  (`damage_mask_inside_part_ratio`) — только если маска повреждения реально
  есть; для bbox-only она `None`;
- доля bbox повреждения, покрытая маской детали
  (`damage_bbox_fraction_covered_by_part`);
- IoU bbox и `mapping_confidence` (эвристика, не калиброванная вероятность);
- альтернативные детали и причины решения.

Правила статусов:

- `confirmed` — только при наличии маски повреждения, сильном перекрытии
  (≥ 0.60), достаточном margin и отсутствии подозрения на перекрытие масок
  деталей;
- `probable` — умеренное перекрытие или bbox-only совпадение (bbox не
  превращается в маску);
- `ambiguous` — повреждение на стыке/перекрывает несколько деталей, близкие
  альтернативы или слабое перекрытие;
- `unassigned` — нет пересечения с распознанными деталями / деталь не
  распознана;
- `unavailable` — детектор деталей недоступен.

`needs_review` поднимается для всего, кроме `confirmed`. Отдельно
обрабатываются: несколько повреждений на разных деталях, конфликт
generic/side-классов и перекрывающиеся маски деталей (прокси перекрытия
детали, причина `part_mask_overlaps_another_part:*`). При недоступности
детектора повреждений pipeline возвращает `status=detector_unavailable`,
`findings=null`; при недоступности деталей повреждения сохраняются, а
mapping получает статус `unavailable`.

## 5. Визуализация

`draw_damage_mapping_debug()` рисует цветные маски и bbox деталей с
подписями, bbox повреждений, контур маски повреждения (если есть), линию
связи «повреждение → деталь», цвет статуса (зелёный confirmed, оранжевый
probable, жёлтый ambiguous, красный unassigned) и нижнюю панель с причинами.

- Все 113 визуализаций: `eval_results_parts_mapping/vis/<image_id>.jpg`.
- Для 14 размеченных фото сохранены **отдельно** оригиналы
  (`eval_results_parts_mapping/examples/originals/`), визуализации
  (`examples/mapped/`), JSON-результаты (`examples/results/`) и визуализации
  Fusion C в `vis/`.
- Примеры: `examples/mapped/ind_FB_1.jpg` (mask-enabled D: подтверждены
  `crack → front_bumper` и `lamp_broken → front_left_light`),
  `examples/mapped/hard_existing_damage_01009.jpg` (ошибка: на крупном плане
  модель деталей не распознала капот/бампер/фару, только `back_glass` и
  `back_right_door` → привязки `unassigned`/неверные `ambiguous`),
  `vis/ind_FC_1.jpg` (Fusion C: несколько повреждений → `hood`, bbox-only
  `probable`).

## 6. Тестирование на реальных фотографиях

### 6.1 Доступный набор 113 фото

Использованы все 113 существующих фото (65 regression + 48 независимых).
Повреждения взяты из сохранённых результатов Fusion C (рекомендуемая
стратегия, bbox-only без масок CarDD), детали прогнаны реальной ONNX-моделью.

| Метрика | Значение |
|---|---|
| Всего фото | 113 |
| Среднее число распознанных деталей на фото | 6.51 |
| Фото без распознанных деталей | 9 (все в existing_65) |
| Всего детекций деталей | 736 |
| existing_65: среднее деталей / фото без деталей | 4.54 / 9 |
| independent_48: среднее деталей / фото без деталей | 9.19 / 0 |
| Всего привязок повреждений (Fusion C) | 165 |
| Статусы привязок | probable 70, unassigned 65, ambiguous 30, confirmed 0* |
| Требуют ручной проверки | 165 / 165 (100%) |
| Повреждённых фото (83): есть хоть какая-то привязка | 62 / 83 |
| Повреждённых фото: есть probable/confirmed | 32 / 83 |

\* При Fusion C у повреждений нет масок (INT8+FP16w — только bbox), поэтому
строгое правило не позволяет поставить `confirmed`: это честно отражает
недостаток локализации bbox. При Fusion D (с масками CarDD) на 14 размеченных
фото появились 8 статусов `confirmed` (см. ниже).

### 6.2 Ручная разметка подвыборки (14 фото) и количественная оценка

Вручную размечены видимые основные детали (56 групп деталей) и 15
повреждений/зон на 14 фото с разными ракурсами (перед/зад, 3/4, крупные
планы, чистые авто, несколько повреждений, стыки). Разметка сделана в
терминах классов модели; side-варианты сгруппированы для оценки общих
деталей, сторона по положению не угадывалась. Файл:
`eval_results_parts_mapping/manual_annotations.json`. Это **не** полная
пиксельная разметка всех деталей и не mask-ground-truth.

| Метрика ручной подвыборки | Fusion C (bbox-only) | Fusion D (маски CarDD) |
|---|---:|---:|
| Recall размеченных групп видимых деталей | 35/56 = 0.625 | 35/56 = 0.625 |
| Пропущенные размеченные группы деталей | 21 | 21 |
| Лишние детекции вне разметки (не обязательно FP) | 19 | 19 |
| Точность primary-part для размеченных повреждений | 6/15 = 0.400 | 6/15 = 0.400 |
| Попадание в probable/confirmed | 6/15 = 0.400 | 6/15 = 0.400 |
| Статусы на 14 фото | probable 18, ambiguous 7, unassigned 8 | confirmed 8, probable 14, ambiguous 5, unassigned 12 |

Пропущенные детали чаще всего в крупных планах/сильно обрезанных кадрах:
`hard_existing_damage_01009` (капот/бампер/фара не распознаны),
`adqval_vehide_31012020_083907image520779` и
`adqval_vehide_14012020_161902image417059` (крупный план двери — 0 деталей),
`vehide_27102020_150009image94508` (стекло/крышка/фонарь не распознаны,
только бампер), `adqval_vehide_17012020_110057image668422` (фара/капот не
распознаны), `adqval_vehide_06012020_092915image418111` (крыло отсутствует
в классах модели, дверь/фара не распознаны). Это главный вывод: на общих
планах модель уверенно находит 6–11 деталей, но на крупных планах и
нетипичных ракурсах качество резко падает.

### 6.3 Качество масок

Эталонной GT-разметки масок в проекте нет, поэтому количественные метрики
сегментации (mask IoU/Dice) **не заявляются**. Визуально маски деталей
адекватны на общих планах (пример `examples/mapped/ind_FB_1.jpg`), но
ошибки классов/дубликаты и пропуски на крупных планах видны. Для честной
метрики масок нужна полигонная разметка деталей — задача следующего этапа.

### 6.4 Latency, CPU, RAM

- Car Parts Detector (113 фото, 4 процесса в eval): avg **1249 мс**,
  median **1164 мс**, p95 **2161 мс**; preprocess ~69 мс, inference
  ~842 мс, postprocess ~336 мс (средние; измерения зависят от загрузки CPU).
- Полный Fusion C + Car Parts + Mapping: avg **12 803 мс**, median
  **12 226 мс**, p95 **16 571 мс** (сумма сохранённой latency Fusion C и
  реального времени деталей; включает вызовы INT8+FP16 + сегментацию деталей).
- Изолированный замер RAM/CPU (WorkingSet, Ryzen 5 2500U, 11.7 GB,
  CPU-only, 1 фото):
  - только детали: после импорта 26.1 MB → после загрузки 98.5 MB → после
    инференса **123.3 MB**, sample wall/CPU 832 / 813 мс;
  - полный pipeline (Fusion C + детали): 26.3 → 490.9 → **758.8 MB**,
    sample wall/CPU 7894 / 7797 мс. Модель деталей добавляет ~0.6 с CPU и
    ~0.2–0.3 GB RSS к Fusion C.
- Вызовы: в полном pipeline на каждый запрос — 1 вызов модели деталей + 2
  вызова damage-моделей (C: INT8 и FP16w); при Fusion D добавляется CarDD.

## 7. API и обратная совместимость

- Новый экспериментальный режим: `AVTOBOT_DETECTOR=cv_pipeline` (алиас
  `full_pipeline`). Стандартный детектор без env не изменён; старые режимы
  `fusion`, `yolo_damage`, `yolo_damage_fp16`, `cardd_seg` сохранены.
- Pipeline: LangGraph `quality_gate` → `damage_fusion` →
  `car_parts_segmentation` → `damage_to_part_mapping`.
- `AssessmentResult` обратно совместимо расширен опциональными полями
  `parts: list[PartInfo] | null` и
  `damage_part_mappings: list[DamagePartMappingInfo] | null`; в legacy
  режимах они `null`. `steps` для старого режима не изменились.
- `damage_part_mappings[*].status` ∈ `confirmed | probable | ambiguous |
  unassigned | unavailable`; `needs_review` явный; при недоступности
  детектора деталей возвращается `unavailable` и warning
  `parts_detector_unavailable:*`; при недоступности fusion —
  `status=detector_unavailable`, `findings=null`, но распознанные детали
  могут быть возвращены.
- Локальный smoke-тест (`AVTOBOT_DETECTOR=cv_pipeline`, FastAPI TestClient):
  `/health` → `detector=cv_pipeline`; `POST /v2/assessment/photo` → 200,
  `status=ok`, `repair_cost=null`, `model={id:"cv_pipeline:fusion:C",
  version:"0.6.0"}`, `steps` из 4 этапов, `parts` (9 деталей) и
  `damage_part_mappings` (1 шт., `probable`) присутствуют.

## 8. Автоматические тесты

- `python -m pytest -q`: **78 passed** (65 существующих тестов сохранены +
  13 новых в `test_parts_mapping.py`).
- Покрыто: декодирование выходных тензоров модели деталей, транспонированный
  layout, пустые/битые тензоры, class-aware NMS, восстановление масок в
  исходных координатах, нормализация классов и отсутствие вывода стороны по
  позиции, lazy init/переиспользование сессии/ошибки модели, сопоставление
  повреждения с деталью (mask и bbox-only), повреждение на стыке двух деталей,
  несколько повреждений на нескольких деталях, конфликт перекрывающихся
  деталей, отсутствие пересечения, недоступность детектора деталей и fusion,
  API/workflow-совместимость, маршрутизация `cv_pipeline`, дефолт Fusion C,
  визуализация.

## 9. Ограничения и следующие шаги

- Модель деталей обучена на ограниченном наборе ракурсов; крупные планы и
  редкие ракурсы часто дают 0 деталей или неверные классы; крыла в классах
  нет; возможны дубликаты/несколько экземпляров одного класса.
- Fusion C по умолчанию не содержит масок повреждений → привязка bbox-only
  даёт только `probable/ambiguous/unassigned`; `confirmed` возможен при
  Fusion D (маски CarDD), но качество CarDD-масок тоже ограничено.
- Ручная разметка маленькая (14 фото, 15 повреждений), нет GT масок;
  количественные выводы предварительные.
- Следующий этап: полигонная разметка деталей/повреждений для mask IoU,
  расширение hard-negative и ракурсов, дообучение/выбор модели с классами
  крыльев/стёкол, калибровка порогов на dev, затем интеграция в расчёт
  стоимости (пока не реализован).

## 10. Изменённые/добавленные файлы

- `parts_detector.py` — новый Car Parts Detector, каталог деталей RU/EN,
  decode/NMS/маски, lazy ONNX Runtime.
- `damage_mapper.py` — новый Damage-to-Part Mapping Engine и визуализация.
- `cv_pipeline.py` — полный экспериментальный CV pipeline.
- `model_registry.py` — `CAR_PARTS_SEG_CONFIG` с pinned revision/SHA256.
- `schemas.py` — обратно совместимые `PartInfo`, `PartMatchInfo`,
  `DamagePartMappingInfo`, опциональные поля `AssessmentResult`.
- `detector.py`, `workflow.py` — маршрут `cv_pipeline` и передача
  parts/mappings/stages; legacy-поведение сохранено.
- `fusion_detector.py` — дефолтная стратегия C (остальные через конфигурацию).
- `test_parts_mapping.py` — 13 новых тестов.
- `scripts/evaluate_parts_mapping.py`,
  `scripts/evaluate_annotated_mask_pipeline.py`,
  `scripts/summarize_parts_mapping.py`, `scripts/measure_parts_ram.py`.
- `models/car_parts_seg.onnx` — скачанная pinned ONNX-модель.
- `eval_results_parts_mapping/` — `results.json`, `summary.json/.md`,
  `manual_annotations.json`, `annotated_mask_results.json`, `resources.json`,
  `vis/`, `examples/{originals,mapped,results}/`.
- `README.md`, `P05_FUSION_REPORT.md`, `P06_PARTS_SEGMENTATION_REPORT.md`,
  `P06_LEARNING_JOURNAL.md`.
