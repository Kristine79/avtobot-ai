# AvtoBot AI: Python backend P0

Рабочий локальный технический прототип. Старый Node.js/TypeScript API и
React-фронтенд не изменены. Это не готовый оценщик повреждений.

## Запуск (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8001
```

OpenAPI/Swagger: http://127.0.0.1:8001/docs
Health: http://127.0.0.1:8001/health

POST /v2/assessment/photo: multipart/form-data, поле photo, JPEG/PNG/WebP.
До 3 MiB на файл, до 20 мегапикселей. Порог разрешения 640x480 условный,
выбран только для проверки маршрутизации, не является оценкой качества.

## Как это работает

FastAPI принимает файл. Pillow проверяет реальный формат и декодирует
изображение. Pydantic проверяет типы. LangGraph запускает граф:

START -> quality_gate -> request_new_photo -> END (если мало пикселей)
                     -> detect -> END (пока detector_unavailable)

Данные о повреждениях и цена всегда null до подключения реального CV.
Уверенность и качество моделей не оцениваются этим прототипом.
Файлы не сохраняются; ключи/API не используются. Нет авторизации, лимитов
публичных запросов и нагрузки: пока запускать только на localhost.

## P0.5: экспериментальный Fusion Engine

`fusion_detector.py` объединяет существующие ONNX-модели:

- `yolo11_int8` — YOLO11m-neg INT8;
- `yolo11_fp16` — YOLO11m-neg FP16w;
- `cardd_seg_int8` — CarDD YOLOv8s-seg INT8 (bbox + instance mask).

Режим API включается переменной окружения:

```powershell
$env:AVTOBOT_DETECTOR = "fusion"
$env:AVTOBOT_FUSION_STRATEGY = "C"  # A-F, по умолчанию C с P0.6
```

С P0.6 рекомендуемая экспериментальная стратегия Fusion Engine — **C**
(INT8 + FP16w с весами классов); её превосходство над A предварительное и
не подтверждено на большой независимой выборке. Остальные стратегии
по-прежнему выбираются через `AVTOBOT_FUSION_STRATEGY`. Стандартный
детектор приложения (без env) не изменён.

Существующие режимы (`yolo_damage`, `yolo_damage_fp16`, `cardd_seg`,
пустой/default) сохранены. Контракт `POST /v2/assessment/photo` не изменён:
возвращаются стандартные `Finding`, `repair_cost=null`, предупреждения в
`warnings`. Confidence моделей не является откалиброванной вероятностью;
спорные детекции помечаются в предупреждениях (`ambiguous_findings_need_review:N`).
Отсутствие детекций не доказывает отсутствие повреждений
(`absence_of_findings_is_not_proof_of_no_damage`).

Экспериментальные материалы и отчёт: `P05_FUSION_REPORT.md`,
`P05_LEARNING_JOURNAL.md`, `eval_results_fusion/`.

Воспроизведение исследования:

```powershell
.\.venv\Scripts\python.exe scripts\fetch_independent_set.py
.\.venv\Scripts\python.exe scripts\run_fusion_eval.py
.\.venv\Scripts\python.exe scripts\summarize_fusion.py
.\.venv\Scripts\python.exe scripts\make_fusion_examples.py
.\.venv\Scripts\python.exe scripts\measure_fusion_ram.py D
```

## P0.6: сегментация деталей и привязка повреждений

Новые модули:

- `parts_detector.py` — Car Parts Detector на `models/car_parts_seg.onnx`
  (YOLO11n-seg, 23 класса из метаданных `names`, маски + bbox, lazy ONNX
  Runtime сессия, CPU-only);
- `damage_mapper.py` — Damage-to-Part Mapping Engine (маски/bbox,
  подтверждённые/предполагаемые/неоднозначные/непривязанные статусы,
  альтернативы, ручная проверка, визуализация);
- `cv_pipeline.py` — экспериментальный полный pipeline:
  Quality Gate → Damage Fusion → Car Parts Segmentation → Damage-to-Part Mapping.

Включение полного CV pipeline (стандартный детектор не меняется):

```powershell
$env:AVTOBOT_DETECTOR = "cv_pipeline"   # алиас: full_pipeline
$env:AVTOBOT_FUSION_STRATEGY = "C"      # можно переопределить, напр. D с масками CarDD
```

Ответ `POST /v2/assessment/photo` обратно совместимо расширен полями
`parts` и `damage_part_mappings` (в legacy-режимах они `null`). Статусы
привязки: `confirmed`, `probable`, `ambiguous`, `unassigned`, `unavailable`.
`repair_cost` по-прежнему `null`; скрытые повреждения не оцениваются.
Модель деталей: `tommy33355/damagelens-onnx` / `car_parts_seg.onnx`, rev
`50bcc7ecc01ae2a572a85b8f62c13844e9ff64d1`, SHA256
`aea07464e059d820b2a459ef0a4289bdbaf3ef7eb8da6d3af3a5fe3fda6fb1ad`,
AGPL-3.0 (база Majorburn/yolov11-carparts-seg); исследовательский прототип.

Отчёт и журнал: `P06_PARTS_SEGMENTATION_REPORT.md`, `P06_LEARNING_JOURNAL.md`,
артефакты: `eval_results_parts_mapping/`.

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_parts_mapping.py
.\.venv\Scripts\python.exe scripts\evaluate_annotated_mask_pipeline.py
.\.venv\Scripts\python.exe scripts\summarize_parts_mapping.py
.\.venv\Scripts\python.exe scripts\measure_parts_ram.py parts
.\.venv\Scripts\python.exe scripts\measure_parts_ram.py pipeline
```

## Следующий этап

1. Установить фактически актуальную базу Git, сохранить локальную работу;
   проверить отслеживание .env и ротировать потенциально раскрытые ключи.
2. Провести отдельный тест Vercel FastAPI + LangGraph, с собственным проектом
   и корневой папкой python-backend. До теста не считать размещение проверенным.
3. Подключить адаптер CV (без фиктивных детекций), хранить bbox/mask и
   уверенность; сравнить модели на одном наборе размеченных фото.
4. Добавить LangChain для структурированного семантического анализа и
   инструментов поиска цен, когда появится проверенный источник.
5. Интегрировать новый API с UI за настройкой; не менять production до проверки.
