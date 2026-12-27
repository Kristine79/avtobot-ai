"""P0.7.2 audit of dev14 vs final holdout 40 WITHOUT model predictions.

Reads only annotations/manifests and image bytes. Computes:
* exact SHA256 duplicate checks;
* perceptual dHash near-duplicate checks;
* filename-series overlap (no vehicle IDs exist in source manifests);
* distribution of dev/final sources/categories and image properties.
Writes eval_results_multimodal/p072/holdout_audit.json.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval_results_multimodal" / "p072" / "holdout_audit.json"
DEV = ROOT / "eval_results_multimodal" / "annotations" / "dev_annotations.json"
FINAL_MANIFEST = (
    ROOT / "eval_results_multimodal" / "annotations" / "final_holdout_manifest.json"
)
FINAL_TEMPLATE = (
    ROOT
    / "eval_results_multimodal"
    / "annotations"
    / "final_holdout_annotations_TEMPLATE.json"
)
IMAGE_DIRS = [
    ROOT / "eval_results_independent" / "images",
    ROOT / "eval_results_new" / "images",
    ROOT / "eval_results" / "images",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(path: Path, size: int = 16) -> int:
    with Image.open(path) as img:
        gray = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
        px = list(gray.getdata())
    bits = 0
    width = size + 1
    for row in range(size):
        for col in range(size):
            left = px[row * width + col]
            right = px[row * width + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def series_key(image_id: str) -> tuple[str, str]:
    # Conservative naming-based grouping; source data has no vehicle IDs.
    m = re.match(r"^(ind_(?:FB|FC|RB|RC|FN|RN))_\d+$", image_id)
    if m:
        return "independent_category", m.group(1)
    m = re.match(r"^(drbimmer_(?:F|R)_(?:Normal|Breakage|Crushed))_[A-Z]+\d+$", image_id)
    if m:
        return "drbimmer_category", m.group(1)
    m = re.match(r"^(adqval_vehide)_(\d{8})_\d+image\d+$", image_id)
    if m:
        return "vehide_date", f"{m.group(1)}_{m.group(2)}"
    m = re.match(r"^(vehide)_(\d{8})_\d+image\d+$", image_id)
    if m:
        return "vehide_date", f"{m.group(1)}_{m.group(2)}"
    m = re.match(r"^(hard_existing_damage)_\d+$", image_id)
    if m:
        return "hard_existing_damage_prefix", m.group(1)
    m = re.match(r"^(stanfordcars_(?:train|test))_\d+$", image_id)
    if m:
        return "stanford_cars_split", m.group(1)
    if image_id.startswith("wikimedia_intact"):
        return "wikimedia", "wikimedia_intact"
    return "other", image_id.split("_")[0]


def main() -> int:
    dev = json.loads(DEV.read_text(encoding="utf-8"))
    manifest = json.loads(FINAL_MANIFEST.read_text(encoding="utf-8"))
    template = json.loads(FINAL_TEMPLATE.read_text(encoding="utf-8"))
    dev_images = dev["images"]
    final_images = {x["image_id"]: x for x in manifest["images"]}

    all_paths: dict[str, Path] = {}
    for x in final_images.values():
        all_paths[x["image_id"]] = ROOT / x["image_path"]
    for image_id, x in dev_images.items():
        all_paths[image_id] = ROOT / x["image_path"]
    for d in IMAGE_DIRS:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.jpg")):
            all_paths.setdefault(p.stem, p)

    hashes: dict[str, str] = {}
    dhashes: dict[str, int] = {}
    dims: dict[str, dict] = {}
    missing: list[str] = []
    for image_id, path in all_paths.items():
        if not path.is_file():
            missing.append(image_id)
            continue
        hashes[image_id] = sha256_file(path)
        dhashes[image_id] = dhash(path)
        with Image.open(path) as img:
            dims[image_id] = {
                "width": img.width,
                "height": img.height,
                "format": img.format,
                "long_side": max(img.width, img.height),
            }

    hash_groups: dict[str, list[str]] = defaultdict(list)
    for image_id, h in hashes.items():
        hash_groups[h].append(image_id)
    exact_duplicates_all = [
        sorted(ids) for ids in hash_groups.values() if len(ids) > 1
    ]

    dev_ids = sorted(dev_images)
    final_ids = sorted(final_images)
    dev_set, final_set = set(dev_ids), set(final_ids)
    assert len(dev_set & final_set) == 0
    dev_hashes = {hashes[i] for i in dev_ids if i in hashes}
    final_hashes = {hashes[i] for i in final_ids if i in hashes}
    exact_overlap_dev_final = sorted(dev_hashes & final_hashes)
    final_sha_groups = defaultdict(list)
    for image_id in final_ids:
        if image_id in hashes:
            final_sha_groups[hashes[image_id]].append(image_id)
    exact_duplicates_within_final = [
        ids for ids in final_sha_groups.values() if len(ids) > 1
    ]

    # Perceptual near-duplicates: dev vs final, and within final.
    # Record closest pairs regardless of threshold, and flag <=24 as candidates.
    dev_final_all_pairs = []
    for d in dev_ids:
        if d not in dhashes:
            continue
        for f in final_ids:
            if f not in dhashes:
                continue
            dev_final_all_pairs.append(
                {
                    "dev": d,
                    "final": f,
                    "dhash_distance": hamming(dhashes[d], dhashes[f]),
                }
            )
    dev_final_all_pairs.sort(key=lambda x: x["dhash_distance"])
    dev_final_pairs = [p for p in dev_final_all_pairs if p["dhash_distance"] <= 24]
    min_dev_final_dist = (
        dev_final_all_pairs[0]["dhash_distance"] if dev_final_all_pairs else None
    )

    final_all_pairs = []
    for i, a in enumerate(final_ids):
        if a not in dhashes:
            continue
        for b in final_ids[i + 1 :]:
            if b not in dhashes:
                continue
            final_all_pairs.append(
                {"a": a, "b": b, "dhash_distance": hamming(dhashes[a], dhashes[b])}
            )
    final_all_pairs.sort(key=lambda x: x["dhash_distance"])
    final_pair_list = [p for p in final_all_pairs if p["dhash_distance"] <= 24]

    # Series overlap
    dev_series = defaultdict(list)
    final_series = defaultdict(list)
    for image_id in dev_ids:
        group, key = series_key(image_id)
        dev_series[(group, key)].append(image_id)
    for image_id in final_ids:
        group, key = series_key(image_id)
        final_series[(group, key)].append(image_id)
    shared_series = []
    for k in sorted(set(dev_series) & set(final_series)):
        shared_series.append(
            {
                "series_type": k[0],
                "series_key": k[1],
                "dev_ids": sorted(dev_series[k]),
                "final_ids": sorted(final_series[k]),
            }
        )
    dev_groups = Counter(series_key(i)[0] for i in dev_ids)
    final_groups = Counter(series_key(i)[0] for i in final_ids)

    # Final source/category distribution from frozen manifest (no predictions)
    source_counts = Counter()
    category_counts = Counter()
    for item in manifest["images"]:
        source = item.get("source_dataset") or item.get("set") or "unknown"
        source_counts[source] += 1
        coarse = (item.get("source_label_only_for_selection") or {}).get("category")
        category_counts[str(coarse)] += 1

    # Template status / completeness (no predictions)
    template_status = Counter(
        v.get("annotation_status") for v in (template.get("images") or {}).values()
    )

    audit = {
        "version": "p072.holdout_audit.v1",
        "generated_on": "2026-12-27",
        "no_model_predictions_opened": True,
        "no_api_calls": True,
        "counts": {
            "dev_images": len(dev_ids),
            "final_images": len(final_ids),
            "all_known_images": len(all_paths),
            "missing_image_files": sorted(missing),
        },
        "overlap": {
            "id_overlap_dev_final": sorted(dev_set & final_set),
            "exact_sha256_overlap_dev_final": exact_overlap_dev_final,
            "exact_duplicates_all": exact_duplicates_all,
            "exact_duplicates_within_final": exact_duplicates_within_final,
            "dhash_candidate_pairs_dev_final_le24": dev_final_pairs[:20],
            "closest_dhash_pairs_dev_final_top10": dev_final_all_pairs[:10],
            "min_dhash_distance_dev_final": min_dev_final_dist,
            "dhash_candidate_pairs_within_final_le24": final_pair_list[:20],
            "closest_dhash_pairs_within_final_top10": final_all_pairs[:10],
            "dhash_bit_length": 256,
            "dhash_note": (
                "dHash is a perceptual similarity screen (256 bits); distance is approximate "
                "and not proof of same vehicle. Exact duplicates are checked by SHA256."
            ),
            "series_overlap_dev_final": shared_series,
            "series_group_counts_dev": dict(dev_groups),
            "series_group_counts_final": dict(final_groups),
            "vehicle_level_note": (
                "Source manifests do not provide a vehicle VIN/ID; vehicle-level independence "
                "cannot be guaranteed from filenames or image hashes. Shared filename-series "
                "prefixes are reported above; they may contain different vehicles/photos."
            ),
        },
        "final_holdout_distribution_from_frozen_manifest": {
            "sources": dict(source_counts),
            "coarse_source_categories": dict(category_counts),
            "annotation_template_status_counts": dict(template_status),
        },
        "dev_distribution": {
            "damage_present_true": sum(1 for v in dev_images.values() if v.get("damage_present")),
            "damage_present_false": sum(1 for v in dev_images.values() if not v.get("damage_present")),
            "damage_units": sum(len(v.get("damages") or []) for v in dev_images.values()),
            "difficulty_tags": dict(
                Counter(tag for v in dev_images.values() for tag in v.get("difficulty_tags") or [])
            ),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)}")
    print(
        f"dev={len(dev_ids)} final={len(final_ids)} id_overlap={len(dev_set & final_set)} "
        f"sha_overlap={len(exact_overlap_dev_final)} exact_dup_all={len(exact_duplicates_all)} "
        f"min_dhash_dev_final={min_dev_final_dist} shared_series={len(shared_series)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
