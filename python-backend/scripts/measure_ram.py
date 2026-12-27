import sys, os, time, subprocess, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from photo import inspect_photo
from model_registry import DAMAGE_MODEL_INT8_CONFIG, DAMAGE_MODEL_FP16_CONFIG, CARDDS_SEG_INT8_CONFIG
from yolo_damage_detector import YoloDamageDetector
from segmentation_detector import YoloSegDetector

def rss_mb():
    out = subprocess.check_output(['powershell', '-NoProfile', '-Command', f"(Get-Process -Id {os.getpid()}).WorkingSet64"], text=True).strip()
    return round(int(out) / 1024 / 1024, 1)

which = sys.argv[1]
import numpy as np
from PIL import Image
from io import BytesIO
buf = BytesIO(); Image.new('RGB', (800, 600), 'white').save(buf, format='JPEG'); data = buf.getvalue()
info = inspect_photo(data)
base = rss_mb()
if which == 'baseline':
    print(json.dumps({'model': which, 'rss_after_import_mb': base}))
    sys.exit(0)
if which == 'yolo11_int8':
    det = YoloDamageDetector(DAMAGE_MODEL_INT8_CONFIG)
elif which == 'yolo11_fp16':
    det = YoloDamageDetector(DAMAGE_MODEL_FP16_CONFIG)
elif which == 'cardd_seg_int8':
    det = YoloSegDetector(CARDDS_SEG_INT8_CONFIG)
else:
    raise SystemExit('unknown')
t0 = time.perf_counter(); det.warmup(); warm_s = time.perf_counter() - t0
mem_load = rss_mb()
det.detect(info, data)
mem_after = rss_mb()
print(json.dumps({'model': which, 'rss_before_load_mb': base, 'rss_after_load_mb': mem_load, 'rss_after_infer_mb': mem_after, 'warmup_s': round(warm_s, 3)}))
