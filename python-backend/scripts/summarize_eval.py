import json, statistics, sys
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent.parent
data = json.load(open(ROOT / 'eval_results_compare' / 'results.json', encoding='utf-8'))
results = data['results']
models = ['yolo11_int8', 'yolo11_fp16', 'cardd_seg_int8']
FINE_LABELS = {'dent', 'scratch', 'crack', 'glass_shatter', 'lamp_broken', 'tire_flat'}

def gt_types(row):
    raw = (row.get('gt_damage_types') or '').strip()
    if not raw:
        return set()
    return {x.strip() for x in raw.split('|') if x.strip()}

def pct(a, b):
    return round(100.0 * a / b, 1) if b else None

summary = {'per_model': {}}
for m in models:
    mrows = [r for r in results if m in r.get('models', {})]
    ok_rows = [r for r in mrows if r['models'][m].get('status') == 'ok']
    err_rows = [r for r in mrows if r['models'][m].get('status') == 'error']
    lat = [r['models'][m]['total_s'] for r in ok_rows if r['models'][m].get('total_s') is not None]
    mm = {
        'images': len(mrows),
        'ok': len(ok_rows),
        'errors': len(err_rows),
        'error_details': [{'image_id': r['image_id'], 'error': r['models'][m].get('error')} for r in err_rows],
        'images_with_findings': sum(1 for r in ok_rows if r['models'][m].get('finding_count', 0) > 0),
        'findings_total': sum(r['models'][m].get('finding_count', 0) for r in ok_rows),
        'latency_s': {
            'avg': round(statistics.mean(lat), 3) if lat else None,
            'median': round(statistics.median(lat), 3) if lat else None,
            'p95': round(sorted(lat)[int(0.95 * (len(lat) - 1))], 3) if lat else None,
            'min': round(min(lat), 3) if lat else None,
            'max': round(max(lat), 3) if lat else None,
        },
        'model_id': ok_rows[0]['models'][m].get('model_id') if ok_rows else None,
        'model_version': ok_rows[0]['models'][m].get('model_version') if ok_rows else None,
    }
    if m == 'cardd_seg_int8':
        for field in ('preprocess_ms', 'inference_ms', 'postprocess_ms'):
            vals = [r['models'][m][field] for r in ok_rows if r['models'][m].get(field) is not None]
            mm['latency_s'][field] = round(statistics.mean(vals), 2) if vals else None
    # per set metrics
    for set_name in ('existing_21', 'new_44', 'all'):
        rows = ok_rows if set_name == 'all' else [r for r in ok_rows if r.get('set') == set_name]
        clean = [r for r in rows if r.get('gt_presence') == 'no_damage']
        damaged = [r for r in rows if r.get('gt_presence') == 'damage']
        fp = [r for r in clean if r['models'][m].get('finding_count', 0) > 0]
        det = [r for r in damaged if r['models'][m].get('finding_count', 0) > 0]
        miss = [r for r in damaged if r['models'][m].get('finding_count', 0) == 0]
        mm.setdefault('sets', {})[set_name] = {
            'clean_n': len(clean),
            'clean_false_positive_n': len(fp),
            'clean_false_positive_rate_pct': pct(len(fp), len(clean)),
            'clean_false_positive_ids': [r['image_id'] for r in fp],
            'damaged_n': len(damaged),
            'damaged_detected_any_n': len(det),
            'damaged_detected_any_rate_pct': pct(len(det), len(damaged)),
            'damaged_missed_n': len(miss),
            'damaged_missed_ids': [r['image_id'] for r in miss],
        }
    # classification on fine-grained GT
    fine_rows = [r for r in ok_rows if gt_types(r) and gt_types(r).issubset(FINE_LABELS)]
    cls_hits = 0
    type_total = Counter(); type_detected = Counter()
    per_type_missed = defaultdict(list)
    extra_false_labels = 0
    for r in fine_rows:
        gt = gt_types(r)
        preds = {f['label'] for f in r['models'][m].get('findings', [])}
        hit = gt & preds
        if hit:
            cls_hits += 1
        for t in gt:
            type_total[t] += 1
            if t in preds:
                type_detected[t] += 1
            else:
                per_type_missed[t].append(r['image_id'])
        extra_false_labels += len(preds - gt)
    mm['fine_gt'] = {
        'images_n': len(fine_rows),
        'any_class_correct_n': cls_hits,
        'any_class_correct_rate_pct': pct(cls_hits, len(fine_rows)),
        'per_gt_type_present': dict(type_total),
        'per_gt_type_detected': dict(type_detected),
        'per_gt_type_missed_ids': {k: v for k, v in per_type_missed.items()},
        'extra_predicted_types_not_in_gt_n': extra_false_labels,
    }
    summary['per_model'][m] = mm

# interaction summary for fusion ideas: for each image, which models detected any / class overlap
fusion = {
    'images': len(results),
    'by_model_any': {},
    'pair_union_any': {},
}
for m in models:
    fusion['by_model_any'][m] = sum(
        1 for r in results
        if r.get('models', {}).get(m, {}).get('status') == 'ok'
        and r['models'][m].get('finding_count', 0) > 0
    )
for a, b in [('yolo11_int8', 'cardd_seg_int8'), ('yolo11_fp16', 'cardd_seg_int8'), ('yolo11_int8', 'yolo11_fp16')]:
    fusion['pair_union_any'][f'{a}+{b}'] = sum(
        1 for r in results
        if any(
            r.get('models', {}).get(m, {}).get('status') == 'ok'
            and r['models'][m].get('finding_count', 0) > 0
            for m in (a, b)
        )
    )
# clean false positives by union pair
for a, b in [('yolo11_int8', 'cardd_seg_int8'), ('yolo11_fp16', 'cardd_seg_int8'), ('yolo11_int8', 'yolo11_fp16')]:
    clean = [r for r in results if r.get('gt_presence') == 'no_damage']
    fp = sum(1 for r in clean if any(
        r.get('models', {}).get(m, {}).get('status') == 'ok'
        and r['models'][m].get('finding_count', 0) > 0
        for m in (a, b)
    ))
    fusion.setdefault('pair_clean_fp', {})[f'{a}+{b}'] = {'clean_n': len(clean), 'fp_n': fp}
summary['fusion_proxy'] = fusion

out = ROOT / 'eval_results_compare' / 'summary.json'
out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False, indent=2))
