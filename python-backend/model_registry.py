from pathlib import Path

from detector import ModelConfig

BASE_DIR = Path(__file__).resolve().parent
FIXTURE_DIR = BASE_DIR / "fixtures"
MODELS_DIR = BASE_DIR / "models"

MINIMAL_FIXTURE_CONFIG = ModelConfig(
    model_id="avtobot-minimal-graph-fixture",
    version="1.0.0",
    sha256="b0ee21319a43faec37f957fbc6bea852500c821e114f9d4eb13a1fd0e7b214c1",
    input_name="input",
    input_shape=[1, 3, 32, 32],
    input_dtype="float32",
    labels=[],
    confidence_threshold=0.25,
    iou_threshold=0.45,
    model_path=FIXTURE_DIR / "minimal_graph.onnx",
    purpose="fixture",
)

# ---------------------------------------------------------------------------
# Model 1: Cekicin damage YOLO11m-neg (detection only)
# Provenance: https://huggingface.co/sosa123454321/cekicin-damage-yolo11m-neg-onnx
# HF revision: ee27c2556a5c873ce2ff959eb7e491bad60c23a8
# License: AGPL-3.0. Base model: shanexf/car-damage-yolo11m-ft.
# Dataset ref: sosa123454321/cekicin-damage-benchmark (AutoDamageIQ/VehiDE + Stanford Cars).
# Terms: research/portfolio prototype, non-commercial evaluation; AGPL network-use
# and upstream data/weight rights must be reviewed separately for commercial use.
# ---------------------------------------------------------------------------
DAMAGE_MODEL_INT8_CONFIG = ModelConfig(
    model_id="sosa123454321/cekicin-damage-yolo11m-neg-onnx",
    version="ee27c2556a5c873ce2ff959eb7e491bad60c23a8/model_quant.onnx",
    sha256="8ce4fd14a2bdfde54dda0aab3ebc1f8b58e23ce1f5d6429337e4675338b4e75c",
    input_name="images",
    input_shape=[1, 3, 640, 640],
    input_dtype="float32",
    labels=["dent", "scratch", "crack", "glass_shatter", "lamp_broken", "tire_flat"],
    confidence_threshold=0.10,  # labels.json recommended.threshold
    iou_threshold=0.45,         # labels.json recommended.nms_iou
    model_path=MODELS_DIR / "model_quant.onnx",
    purpose="damage_detection",
)

DAMAGE_MODEL_FP16_CONFIG = ModelConfig(
    model_id="sosa123454321/cekicin-damage-yolo11m-neg-onnx",
    version="ee27c2556a5c873ce2ff959eb7e491bad60c23a8/model_fp16w.onnx",
    sha256="36decd7c9e01a5d8e91ceff896076bbc3fc224b0ba6796699b231f0f4a0cecef",
    input_name="images",
    input_shape=[1, 3, 640, 640],
    input_dtype="float32",
    labels=["dent", "scratch", "crack", "glass_shatter", "lamp_broken", "tire_flat"],
    confidence_threshold=0.10,
    iou_threshold=0.45,
    model_path=MODELS_DIR / "model_fp16w.onnx",
    purpose="damage_detection",
)

# ---------------------------------------------------------------------------
# Model 2: CarDD YOLOv8s-seg (detection + instance masks)
# Provenance: https://huggingface.co/sosa123454321/cekicin-cardd-yolov8s-seg-onnx
# HF revision: e1d63c46f21c8d92b8a21d7860a5fbbaf0f1e195
# License: AGPL-3.0. Base model: abdullahg7/cardd-yolov8s v2.0.
# CarDD dataset: academic, non-commercial research licence. Research/demo only;
# for commercial use retrain on commercially usable data.
# ---------------------------------------------------------------------------
CARDDS_SEG_INT8_CONFIG = ModelConfig(
    model_id="sosa123454321/cekicin-cardd-yolov8s-seg-onnx",
    version="e1d63c46f21c8d92b8a21d7860a5fbbaf0f1e195/model_quant.onnx",
    sha256="f0a92f7959348fc2e7beed4a0156e23c4779412b6a41c3bf70b4bc5e575a0050",
    input_name="images",
    input_shape=[1, 3, 640, 640],
    input_dtype="float32",
    labels=["dent", "scratch", "crack", "glass_shatter", "lamp_broken", "tire_flat"],
    confidence_threshold=0.25,  # README recommended threshold
    iou_threshold=0.45,
    model_path=MODELS_DIR / "cardd_yolov8s_seg_quant.onnx",
    purpose="damage_detection",
)

# ---------------------------------------------------------------------------
# Model 3: Car parts instance segmentation (P0.6, research prototype)
# File: tommy33355/damagelens-onnx / car_parts_seg.onnx
# HF revision: 50bcc7ecc01ae2a572a85b8f62c13844e9ff64d1
# Size: 11,512,470 bytes; SHA256 pinned below.
# Base weights: Majorburn/yolov11-carparts-seg (revision cff8060c...).
# Architecture: Ultralytics YOLO11n-seg, 23 classes, dynamic input, opset 17.
# License: AGPL-3.0 (Ultralytics lineage). Port of an already exported ONNX;
# research/portfolio prototype only. Class names come from ONNX metadata
# key `names`; do not add classes that are absent from the model.
# ---------------------------------------------------------------------------
CAR_PART_LABELS = [
    "back_bumper",
    "back_door",
    "back_glass",
    "back_left_door",
    "back_left_light",
    "back_light",
    "back_right_door",
    "back_right_light",
    "front_bumper",
    "front_door",
    "front_glass",
    "front_left_door",
    "front_left_light",
    "front_light",
    "front_right_door",
    "front_right_light",
    "hood",
    "left_mirror",
    "object",
    "right_mirror",
    "tailgate",
    "trunk",
    "wheel",
]

CAR_PARTS_SEG_CONFIG = ModelConfig(
    model_id="tommy33355/damagelens-onnx/car_parts_seg.onnx",
    version="50bcc7ecc01ae2a572a85b8f62c13844e9ff64d1/car_parts_seg.onnx",
    sha256="aea07464e059d820b2a459ef0a4289bdbaf3ef7eb8da6d3af3a5fe3fda6fb1ad",
    input_name="images",
    input_shape=[1, 3, 640, 640],
    input_dtype="float32",
    labels=list(CAR_PART_LABELS),
    confidence_threshold=0.25,
    iou_threshold=0.45,
    model_path=MODELS_DIR / "car_parts_seg.onnx",
    purpose="car_parts_segmentation",
)

# Backward-compatible alias used by older code paths.
DAMAGE_MODEL_CANDIDATE_CONFIG = DAMAGE_MODEL_INT8_CONFIG
