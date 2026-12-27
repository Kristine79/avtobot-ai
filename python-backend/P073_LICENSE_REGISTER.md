# P0.7.3 — License / Source Register

Дата: 2026-12-27. Фиксация только по найденным в репозитории артефактам и публичным страницам/metadata, проверенным в этой сессии. Юридическое заключение не делалось.

## 1) Модели (локальные веса)

| Артефакт | Источник | Ревизия/версия | Лицензия (как указано) | Ограничения / заметки |
|---|---|---|---|---|
| `models/model_quant.onnx` (20 581 635 B) | `sosa123454321/cekicin-damage-yolo11m-neg-onnx` | HF rev `ee27c2556a5c873ce2ff959eb7e491bad60c23a8` | **AGPL-3.0** (model_registry / отчёты) | База: `shanexf/car-damage-yolo11m-ft`. Датасет ref: AutoDamageIQ/VehiDE + Stanford Cars. Research/non-commercial; network-use AGPL и права upstream требуют отдельной юрпроверки перед коммерцией. |
| `models/model_fp16w.onnx` (40 318 111 B) | тот же repo | тот же rev | **AGPL-3.0** | Тот же provenance/ограничения. |
| `models/cardd_yolov8s_seg_quant.onnx` (12 376 800 B) | `sosa123454321/cekicin-cardd-yolov8s-seg-onnx` | HF rev `e1d63c46f21c8d92b8a21d7860a5fbbaf0f1e195` | **AGPL-3.0** (model_registry) | База: `abdullahg7/cardd-yolov8s` v2.0. CarDD отмечен как academic non-commercial; использовать только с проверкой прав. |
| `models/car_parts_seg.onnx` (11 512 470 B) | `tommy33355/damagelens-onnx` | HF rev `50bcc7ecc01ae2a572a85b8f62c13844e9ff64d1`, SHA256 `aea07464...b1ad` | **AGPL-3.0** (ONNX metadata: `Ultralytics ... AGPL-3.0 License https://ultralytics.com/license`) | База: `Majorburn/yolov11-carparts-seg`. Ultralytics/AGPL network-use clause релевантна для SaaS. |

## 2) Датасеты / изображения, уже используемые локально

| Датасет/источник | Где в репо | Лицензия/условия (как указано в манифестах/README проекта) | Ограничения |
|---|---|---|---|
| VehiDE / AutoDamageIQ val subset | `eval_results_new/manifest.json`, `test_sample_manifest.json`, `eval_results/images` | **CC-BY-4.0** (указано в manifest: “(CC-BY-4.0, VehiDE origin)”) | Проверить оригинальный текст лицензии/атрибуцию перед публикацией; overlap с training lineage Cekicin. |
| AutoDamageIQ train (CarDD-origin) sample | `eval_results_new/manifest.json` (5 фото) | **CC-BY-4.0** (указано в manifest) | CarDD-origin; academic/non-commercial ограничения CarDD отдельно проверить. |
| DrBimmer `comprehensive-car-damage` | `eval_results_independent/manifest.json`, часть `eval_results_new` | **MIT** (указано в manifest) | Coarse labels only; не полная GT. |
| Stanford Cars (tanganke/stanford_cars HF) | `eval_results_new/manifest.json`, `eval_results/extra_no_damage.json` | Требует проверки оригинальной лицензии Stanford Cars/HF card (в репо не зафиксирован полный текст) | Использовались как clean/no-damage примеры. |
| Wikimedia Commons images | `eval_results/report.json`, `eval_results_new/manifest.json` | **CC BY-SA 4.0** для конкретного файла в report (пример `wikimedia_car_door_dent.jpg`) | Проверять лицензию/атрибуцию на каждый файл отдельно. |

## 3) Внешние кандидаты (проверены по документации/metadata, не скачивались)

| Источник | URL | Лицензия (как указано) | Наблюдение / риск |
|---|---|---|---|
| Humans in the Loop — Car Parts and Car Damages Dataset | https://humansintheloop.org/resources/datasets/car-parts-and-car-damages-dataset/ | **CC0 1.0** (страница HITL: “dedicated to the public domain... under CC0 1.0 license”) | Доступ через форму; скачивание не выполнялось. |
| HF mirror `DrBimmer/car-parts-and-damage-dataset` | https://huggingface.co/datasets/DrBimmer/car-parts-and-damage-dataset | **MIT** (HF card/tags/API `license:mit`) | **Расхождение лицензии с HITL (CC0) vs HF (MIT).** Нужно подтвердить первоисточник и применимую лицензию перед использованием в продукте/публикации. Также замечена странность структуры/meta (см. GT inventory). |

## 4) Roboflow / Car Damage (поиск)

- Roboflow/`detect.roboflow.com`/`serverless.roboflow.com`/`ROBOFLOW*` в текущем репозитории и git-истории **не найдены**.
- Название проекта/версия модели/классы Roboflow в репозитории не восстановлены (следов нет).
- Если интеграция была в другом репозитории/внешней версии, требуется внешний источник.

## 5) Gemini / кэш

- `eval_results_multimodal/p071_live/cache` (37 JSON) проверен на секреты паттерн-сканом: совпадений не найдено.
- `provider_research.json` содержит placeholder `api_key` поля, не реальные ключи.
- `.env`/`.env.local` содержат секреты локально (не читались/не копировались в бэкап/не включаются в git).

## 6) Практическое правило для проекта (рекомендация)

- Перед любым внешним использованием/продактом: отдельно подтвердить AGPL-обязательства для всех 4 ONNX моделей (включая network-use) и права на upstream datasets/weights.
- Перед использованием HITL/HF damage-parts polygons: зафиксировать, какая лицензия считается источником истины (HITL CC0 или HF MIT) и сохранить доказательство.
- Для изображений Wikimedia/CC-BY датасетов хранить атрибуцию и source URL в manifest.
