import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
data = json.load(open(ROOT / 'eval_results_compare' / 'results.json', encoding='utf-8'))
rows = data['results']
def fmt(mrec):
    if not mrec: return '—'
    if mrec.get('status') == 'error': return 'ERROR'
    fs = mrec.get('findings', [])
    if not fs: return '—'
    # unique labels with max conf
    best = {}
    for f in fs:
        best[f['label']] = max(best.get(f['label'], 0), f['confidence'])
    return ', '.join(f"{k} {v:.2f}" for k, v in sorted(best.items(), key=lambda x: -x[1]))
lines = ['| image | set | GT | YOLO11m INT8 | YOLO11m FP16w | CarDD seg INT8 |', '|---|---|---|---|---|---|']
for r in rows:
    gt = r.get('gt_damage_types') or 'none'
    ms = r.get('models', {})
    lines.append(f"| {r['image_id']} | {r['set']} | {gt} | {fmt(ms.get('yolo11_int8'))} | {fmt(ms.get('yolo11_fp16'))} | {fmt(ms.get('cardd_seg_int8'))} |")
out = ROOT / 'eval_results_compare' / 'per_image_table.md'
out.write_text('\n'.join(lines), encoding='utf-8')
print('rows', len(rows), 'written', out)
