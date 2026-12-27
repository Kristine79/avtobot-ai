import json, time, os, statistics, sys
from pathlib import Path
from io import BytesIO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from detector import OnnxDetector
from model_registry import (
    DAMAGE_MODEL_INT8_CONFIG,
    DAMAGE_MODEL_FP16_CONFIG,
    CARDDS_SEG_INT8_CONFIG,
)
from yolo_damage_detector import YoloDamageDetector, draw_findings
from segmentation_detector import YoloSegDetector, draw_segments
from photo import inspect_photo

ROOT = Path('.')
OUT = ROOT / 'eval_results_compare'
(OUT / 'vis' / 'yolo11_int8').mkdir(parents=True, exist_ok=True)
(OUT / 'vis' / 'yolo11_fp16').mkdir(parents=True, exist_ok=True)
(OUT / 'vis' / 'cardd_seg_int8').mkdir(parents=True, exist_ok=True)

# ---- Unified manifests ----
existing_manifest = []
report = json.load(open('eval_results/report.json', encoding='utf-8'))
extra = json.load(open('eval_results/extra_no_damage.json', encoding='utf-8'))
for r in report['results']:
    if not r.get('download_ok'):
        continue
    existing_manifest.append({
        'image_id': r['image_id'],
        'image_path': f"eval_results/images/{r['image_id']}.jpg",
        'gt_damage_types': r.get('gt_damage_types', ''),
        'gt_presence': 'damage' if r.get('gt_damage_types') else 'no_damage',
        'gt_reliability': 'dataset_yolo_labels' if r.get('gt_damage_types') else 'no_damage_source',
        'category': 'existing_21',
        'source': r.get('source', ''),
    })
for r in extra:
    if not r.get('download_ok', True):
        continue
    existing_manifest.append({
        'image_id': r['image_id'],
        'image_path': f"eval_results/images/{r['image_id']}.jpg",
        'gt_damage_types': r.get('gt_damage_types', ''),
        'gt_presence': 'damage' if r.get('gt_damage_types') else 'no_damage',
        'gt_reliability': 'no_damage_source',
        'category': 'existing_21',
        'source': r.get('source', ''),
    })

new_manifest = json.load(open('eval_results_new/manifest.json', encoding='utf-8'))
for m in new_manifest:
    m['image_path'] = f"eval_results_new/images/{m['image_id']}.jpg"

# ---- Models ----
models = {
    'yolo11_int8': YoloDamageDetector(DAMAGE_MODEL_INT8_CONFIG),
    'yolo11_fp16': YoloDamageDetector(DAMAGE_MODEL_FP16_CONFIG),
    'cardd_seg_int8': YoloSegDetector(CARDDS_SEG_INT8_CONFIG),
}
warmup = {}
for name, det in models.items():
    t0 = time.perf_counter()
    det.warmup()
    warmup[name] = round(time.perf_counter() - t0, 3)
print('WARMUP', warmup, flush=True)

def color_stats(data):
    try:
        with Image.open(BytesIO(data)) as im:
            arr = np.asarray(im.convert('RGB').resize((64, 64)), dtype=np.float32)
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        mx = arr.max(axis=2); mn = arr.min(axis=2)
        sat = (mx - mn) / np.maximum(mx, 1.0)
        return {
            'mean_luma': round(float(luma.mean()), 1),
            'mean_saturation': round(float(sat.mean()), 3),
            'bright_fraction': round(float((luma > 235).mean()), 3),
            'dark_fraction': round(float((luma < 50).mean()), 3),
        }
    except Exception:
        return {}

results = []
out_path = OUT / 'results.json'

def run_all(manifest, set_name):
    for item in manifest:
        path = ROOT / item['image_path']
        row = {
            'image_id': item['image_id'],
            'set': set_name,
            'image_path': item['image_path'],
            'source': item.get('source', ''),
            'category': item.get('category', ''),
            'gt_damage_types': item.get('gt_damage_types', ''),
            'gt_presence': item.get('gt_presence', ''),
            'gt_reliability': item.get('gt_reliability', ''),
            'gt_boxes_yolo': item.get('gt_boxes_yolo', ''),
            'independence': item.get('independence', ''),
            'models': {},
        }
        try:
            data = path.read_bytes()
            info = inspect_photo(data)
            row['photo'] = {'width': info.width, 'height': info.height, 'format': info.format, 'bytes': len(data)}
            row['color_stats'] = color_stats(data)
            for mname, det in models.items():
                t0 = time.perf_counter()
                try:
                    if mname == 'cardd_seg_int8':
                        analysis = det.analyze(data)
                        dt = time.perf_counter() - t0
                        findings = [s.finding for s in analysis.segments]
                        vis = draw_segments(data, analysis.segments)
                        mrec = {
                            'status': 'ok',
                            'findings': [f.model_dump() for f in findings],
                            'finding_count': len(findings),
                            'max_confidence': max([f.confidence for f in findings], default=None),
                            'total_s': round(dt, 4),
                            'preprocess_ms': round(analysis.preprocess_ms, 2),
                            'inference_ms': round(analysis.inference_ms, 2),
                            'postprocess_ms': round(analysis.postprocess_ms, 2),
                            'output_shapes': analysis.output_shapes,
                            'model_id': det.config.model_id,
                            'model_version': det.config.version,
                        }
                    else:
                        res = det.detect(info, data)
                        dt = time.perf_counter() - t0
                        findings = res.findings or []
                        vis = draw_findings(data, findings)
                        mrec = {
                            'status': res.status,
                            'findings': [f.model_dump() for f in findings],
                            'finding_count': len(findings),
                            'max_confidence': max([f.confidence for f in findings], default=None),
                            'total_s': round(dt, 4),
                            'model_id': det.config.model_id,
                            'model_version': det.config.version,
                        }
                    (OUT / 'vis' / mname / f"{item['image_id']}.jpg").write_bytes(vis)
                    row['models'][mname] = mrec
                except Exception as e:
                    row['models'][mname] = {'status': 'error', 'error': f"{type(e).__name__}:{e}"}
        except Exception as e:
            row['error'] = f"{type(e).__name__}:{e}"
        results.append(row)
        out_path.write_text(json.dumps({'warmup': warmup, 'results': results}, ensure_ascii=False), encoding='utf-8')
        summary = {m: (row['models'].get(m, {}).get('finding_count'), row['models'].get(m, {}).get('total_s')) for m in models}
        print(item['image_id'], item.get('category'), row.get('gt_damage_types'), summary, flush=True)

run_all(existing_manifest, 'existing_21')
run_all(new_manifest, 'new_44')
print('DONE', len(results), flush=True)
