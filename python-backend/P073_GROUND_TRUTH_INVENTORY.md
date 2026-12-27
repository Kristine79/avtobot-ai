# P0.7.3 — Ground Truth Inventory / Independent Holdout Proposal

Дата: 2026-12-27. Только документация/проверка существующих данных; новых аннотаций/AI-разметки не создавалось.

## 1) Что уже есть (оригинальные/ручные/источниковые данные)

| Источник / артефакт | Кол-во | Тип разметки | Можно использовать для | Ограничения |
|---|---:|---|---|---|
| `eval_results_new/manifest.json` (VehiDE val, AutoDamageIQ subset) | 23 фото с bbox | Оригинальные YOLO bbox + coarse damage types (`scratch/dent/crack/glass_shatter/lamp_broken/tire_flat`) | dev benchmark: image-level damage presence, type-level (ограниченно), **локализация bbox** (48 боксов) | Не independent от VehiDE/AutoDamageIQ-связанных моделей; только val subset; 4 класса из 6 представлены в боксовой части? фактически 6 классов в типах, но боксы только у 23 |
| `test_sample_manifest.json` (VehiDE val, AutoDamageIQ) | 15 фото, 57 bbox | Оригинальные YOLO bbox (`gt_boxes_yolo`, нормализованные cx,cy,w,h) + `gt_damage_types` | dev benchmark: локализация/type/presence на существующих 15 фото | **Не независимый**: все 15 = VehiDE val; пересечение с report.json 15/15; пересечение с dev14=2, final40=2; пересечение с new_manifest=0 (но это те же eval_results/images) |
| `eval_results/report.json` + `eval_results/extra_no_damage.json` | 15 damage + 6 clean = 21 | Coarse `gt_damage_types` / no_damage; source URLs | image-level presence/type (coarse) | 5 download_ok=false в report; нет bbox в report; маленький набор |
| `eval_results_new/manifest.json` (DrBimmer comprehensive-car-damage) | 12 фото (8 damage / 4 clean) | Coarse class label от источника (`breakage/crushed/normal`) | image-level presence, грубая severity/category | Нет bbox/масок/точных типов повреждений |
| `eval_results_independent/manifest.json` (DrBimmer comprehensive-car-damage) | 48 фото | Coarse class label (`F/R Normal/Breakage/Crushed`) | image-level presence / coarse damage category | Нет bbox/масок/точных типов; vehicle-level независимость от обучающих данных моделей не доказана |
| `eval_results_parts_mapping/manual_annotations.json` | 14 фото | Ручная (человек): visible parts, 15 damage units, expected part groups | dev-only: part recall, damage-to-part mapping, type/part match | Не полная, без bbox/масок, маленькая выборка (2 clean) |
| `eval_results_multimodal/annotations/dev_annotations.json` | 14 фото | Производная ручная разметка P0.7 (15 damage units) | dev14 benchmark A–E, сравнение VLM/CV | Те же ограничения + greedy matching/малая выборка |
| `eval_results_multimodal/annotations/final_holdout_manifest.json` | 40 фото | Только manifest (IDs/paths/hashes), **без GT** | будущий holdout-контейнер | Ручная разметка отменена пользователем; vehicle-level независимость не гарантирована |

## 2) Проверка `test_sample_manifest.json` (57 GT bbox / 15 фото)

Проверено скриптом (локально, без изменения файлов):

- Записей: **15**; все локально присутствуют в `eval_results/images/`.
- Все 15 совпадают с damage-записями `eval_results/report.json` (те же VehiDE val AutoDamageIQ).
- Всего bbox: **57** (`gt_boxes_yolo` JSON, нормализованный YOLO формат cx,cy,w,h).
- Классы bbox: `scratch=25, dent=15, crack=10, glass_shatter=7` (классы `lamp_broken`, `tire_flat` не представлены).
- Координаты: все в диапазоне [0,1], границы боксов внутри изображения (bad=0).
- Дубликаты ID: нет.
- Пересечения: `new_manifest=0`, `independent=0`, `report.json=15/15`, `dev14=2`, `final40=2`.
- Размеры изображений соответствуют report.json (проверено по фактическим файлам).

**Происхождение:** VehiDE validation subset через AutoDamageIQ (`tugberkkalay/autodamageiq-vehicle-damage-dataset val`, CC-BY-4.0, VehiDE origin) — те же 15 фото, что уже использовались в раннем eval.

**Риск overlap с обучением моделей:** ВЫСОКИЙ/НЕИСКЛЮЧЁН для Cekicin damage models (датасетная линейка AutoDamageIQ/VehiDE + Stanford Cars указана в provenance модели). Для CarDD/DrBimmer это не прямой DrBimmer источник, но VehiDE/AutoDamageIQ lineage требует осторожности. Поэтому использовать только как **dev/localization sanity-check**, не как независимый финальный holdout.

**Статус:** ничего не удалялось; манифест пригоден для переиспользования в dev benchmark (bbox localization/type checks) с пометкой `dev_non_independent_vehide_val`.

## 3) Внешние источники с оригинальными аннотациями (проверено по документации/metadata)

### 3.1 Humans in the Loop — Car Parts and Car Damages Dataset (HITL)
- URL: https://humansintheloop.org/resources/datasets/car-parts-and-car-damages-dataset/
- Заявлено: 1812 изображений, 998 car parts + 814 car damages, 24 851 полигон.
- Разметка: **polygon segmentation**.
- Классы parts (21): Windshield, Back-windshield, Front-window, Back-window, Front-door, Back-door, Front-wheel, Back-wheel, Front-bumper, Back-bumper, Headlight, Tail-light, Hood, Trunk, License-plate, Mirror, Roof, Grille, Rocker-panel, Quarter-panel, **Fender**.
- Классы damages (8): Dent, Cracked, Scratch, Flaking, Broken part, Paint chip, Missing part, Corrosion.
- Лицензия на странице HITL: **CC0 1.0** (public domain dedication).
- Доступ: форма на сайте (прямая ссылка на архив не проверялась; скачивание не выполнялось).

### 3.2 HF mirror — `DrBimmer/car-parts-and-damage-dataset`
- URL: https://huggingface.co/datasets/DrBimmer/car-parts-and-damage-dataset
- HF API (проверено): `gated=false`, `disabled=false`, `lastModified=2025-03-27T17:00:59Z`, `sha=2dbf46f7e23eb0d6f551d38e4f77a11fe9d045b9`, downloads ~10605, likes 2.
- Лицензия в HF card/tags: **MIT** (расхождение с HITL CC0 — требует фиксации перед использованием).
- Структура: `Car damages dataset/File1/{img,ann}/...` и `Car parts dataset/File1/{img,ann}/...`, Supervisely-подобные JSON-аннотации (`objects[].classTitle`, `objects[].points.exterior`, polygon).
- meta.json (проверено): `Car parts dataset/meta.json` содержит 8 damage-классов (Scratch/Cracked/Dent/Flaking/Broken part/Paint chip/Missing part/Corrosion) — **похоже на инвертированное именование папок/meta**; `Car damages dataset/meta.json` содержит 21 part-класс (включая `Fender`, `Quarter-panel`, `Rocker-panel`). Это нужно перепроверить при реальной загрузке.
- Размер: ~3.31 GB (по HF card), 7255 файлов в дереве. **Большой архив не скачивался.**

### 3.3 Наблюдение по «крыльям»
- В HITL/HF есть класс **`Fender`** (крыло) и **`Quarter-panel`** — это закрывает отсутствие `fender` в текущей модели сегментации.
- Но класс **не разделён на переднее/заднее/левое/правое** в схеме меток; различение front/rear/left/right потребует либо отдельной пост-обработки по позиции/контексту, либо доп. разметки/маппинга. Это ограничение нужно учитывать в P0.8/holdout.

## 4) Предложение нового независимого holdout (без скачивания/разметки сейчас)

Старый final40 (`eval_results_multimodal/annotations/final_holdout_manifest.json`) **не менять**.

### Принцип
Не требовать один датасет на всё. Разделить тестирование по задачам:

| Задача | Источник-кандидат | Тип GT | Независимость / ограничение |
|---|---|---|---|
| Presence (есть/нет повреждения) | DrBimmer `comprehensive-car-damage` (уже локально 48) + доп. clean из Stanford/Wikimedia (уже локально) | coarse class / no_damage | DrBimmer coarse labels уже использованы как independent48; для новых моделей — проверить, не входил ли в training. Vehicle-level ID нет. |
| Тип повреждения | VehiDE/AutoDamageIQ val bbox subset (локально 23+15, 48/57 bbox) | bbox + damage type | **Не independent** для Cekicin/VehiDE lineage; использовать как dev/calibration, не финальный proof. |
| Локализация повреждений (bbox) | Те же VehiDE val боксы (локально) | YOLO bbox | Тот же caveat по overlap. |
| Локализация/сегментация повреждений (mask) | HITL/HF car damages polygons (814 images) — после оценки лицензии/структуры | polygon mask | **Потенциально independent** от текущих damage models, но нужно подтвердить: не использовался ли в обучении Cekicin/CarDD/других; скачать только после оценки. |
| Распознавание кузовных деталей (parts seg) | HITL/HF car parts polygons (998 images) | polygon mask, 21 класс incl. Fender/Quarter-panel | Может пересекаться с источниками, близкими к Majorburn/Ultralytics carparts-seg? Требует проверки происхождения. |
| Соответствие повреждение↔деталь | Связка damage polygons + parts polygons на общих изображениях? Нужно проверить, есть ли попарное соответствие в HITL/HF структуре (отдельные датасеты parts/damages могут быть разными фото). | composite | Риск: parts и damages — разные поднаборы (998 и 814), возможно без попарного соответствия. |

### Практический следующий шаг (без скачивания сейчас)
1. Подтвердить лицензию HITL/HF (CC0 на сайте vs MIT на HF) — зафиксировать в LICENSE register.
2. Проверить структуру HF: являются ли parts/damages одними и теми же фото или разными наборами; есть ли image-level pairing.
3. Оценить объём скачивания (3.31 GB) и скачать только метаданные/малую выборку после отдельного подтверждения.
4. Для damage-type независимого holdout рассмотреть CarDD/COCO-Car-Damage subsets с оригинальной разметкой, но сначала проверить overlap с обучением CarDD-модели.
5. Если vehicle-level независимость нельзя подтвердить (нет VIN) — помечать результат как `image-level independent`, `vehicle-level unknown`.

## 5) Ограничения

- Не скачаны большие архивы HITL/HF.
- Не выполнялась ручная разметка.
- AI-предсказания не использовались как GT.
- Старый final40 не изменён.
- `test_sample_manifest.json` не удалён.
