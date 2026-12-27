"""Prepare P0.7 dev annotations and a reserved final holdout manifest.

The 14-photo dev set is derived only from the existing P0.6 manual annotations
(manual_annotations.json). No model outputs are used as ground truth.
The final holdout is a separate 40-photo selection from the existing 113-photo
pool, excluding all dev images; its annotation template is intentionally empty
and marked pending_manual_review. The benchmark refuses to score a final split
whose annotations are not complete and marked manually verified.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval_results_multimodal"
ANN = OUT / "annotations"
DEV_SOURCE = ROOT / "eval_results_parts_mapping" / "manual_annotations.json"
FUSION_RESULTS = ROOT / "eval_results_fusion" / "results.json"
NEW_MANIFEST = ROOT / "eval_results_new" / "manifest.json"
IND_MANIFEST = ROOT / "eval_results_independent" / "manifest.json"

# Manual conversion of the existing P0.6 descriptions into benchmark fields.
# acceptable_damage_types uses the P0.7 canonical taxonomy; expected_part_groups
# uses the same part groups as P0.6 manual annotations (side-specific labels grouped,
# side is NOT inferred from image position).
DEV_EXTRA: dict[str, dict] = {
    "drbimmer_F_Normal_FN_101": {
        "damage_present": False,
        "damages": [],
        "difficulty_tags": ["clean_vehicle"],
    },
    "drbimmer_R_Normal_RN_101": {
        "damage_present": False,
        "damages": [],
        "difficulty_tags": ["clean_vehicle"],
    },
    "ind_FC_1": {
        "damage_present": True,
        "damages": [
            {
                "id": "d1",
                "description": "crushed hood/upper front",
                "acceptable_damage_types": ["crushed", "breakage", "dent"],
                "expected_part_groups": ["hood"],
            },
            {
                "id": "d2",
                "description": "damaged front bumper",
                "acceptable_damage_types": ["breakage", "dent", "scratch", "crushed"],
                "expected_part_groups": ["front_bumper"],
            },
        ],
        "difficulty_tags": ["multiple_damages", "front_close_up"],
    },
    "ind_FB_1": {
        "damage_present": True,
        "damages": [
            {
                "id": "d1",
                "description": "broken lower front bumper",
                "acceptable_damage_types": ["breakage", "crack", "dent", "scratch"],
                "expected_part_groups": ["front_bumper"],
            },
            {
                "id": "d2",
                "description": "scraped fender/light area near front",
                "acceptable_damage_types": ["scratch", "dent", "breakage"],
                "expected_part_groups": ["front_light", "front_bumper", "front_door"],
            },
        ],
        "difficulty_tags": ["multiple_damages", "fender_absent_from_cv_classes"],
    },
    "ind_RC_1": {
        "damage_present": True,
        "damages": [
            {
                "id": "d1",
                "description": "rear bumper/trunk corner scrape and dent",
                "acceptable_damage_types": ["scratch", "dent"],
                "expected_part_groups": ["back_bumper", "trunk_or_tailgate"],
            }
        ],
        "difficulty_tags": ["rear_three_quarter", "multi_part_boundary"],
    },
    "ind_RB_1": {
        "damage_present": True,
        "damages": [
            {
                "id": "d1",
                "description": "rear bumper lower-left crack/scrape",
                "acceptable_damage_types": ["crack", "scratch"],
                "expected_part_groups": ["back_bumper"],
            }
        ],
        "difficulty_tags": ["rear_three_quarter"],
    },
    "hard_existing_damage_01009": {
        "damage_present": True,
        "damages": [
            {
                "id": "d1",
                "description": "shattered front light and bent hood edge",
                "acceptable_damage_types": [
                    "glass_shatter",
                    "lamp_broken",
                    "breakage",
                    "dent",
                ],
                "expected_part_groups": ["front_light", "hood"],
            },
            {
                "id": "d2",
                "description": "damaged front bumper corner",
                "acceptable_damage_types": ["breakage", "dent", "scratch"],
                "expected_part_groups": ["front_bumper"],
            },
        ],
        "difficulty_tags": [
            "close_up",
            "multiple_damages",
            "part_junction",
            "parts_model_misses_parts",
        ],
    },
    "adqval_vehide_02012020_103156image673083": {
        "damage_present": True,
        "damages": [
            {
                "id": "d1",
                "description": "marked/scratched rear lamp housing",
                "acceptable_damage_types": ["scratch", "breakage", "lamp_broken"],
                "expected_part_groups": ["back_light"],
            }
        ],
        "difficulty_tags": ["close_up", "dataset_label_disagrees_with_visible_evidence"],
    },
    "adqval_vehide_06012020_092915image418111": {
        "damage_present": True,
        "damages": [
            {
                "id": "d1",
                "description": "scratch on front fender/door area",
                "acceptable_damage_types": ["scratch"],
                "expected_part_groups": ["front_door", "front_bumper"],
            }
        ],
        "difficulty_tags": ["close_up", "fender_absent_from_cv_classes"],
    },
    "adqval_vehide_31012020_083907image520779": {
        "damage_present": True,
        "damages": [
            {
                "id": "d1",
                "description": "dent/scratch on front door",
                "acceptable_damage_types": ["dent", "scratch"],
                "expected_part_groups": ["front_door"],
            }
        ],
        "difficulty_tags": ["close_up", "strong_reflections", "parts_model_zero_parts"],
    },
    "adqval_vehide_14012020_161902image417059": {
        "damage_present": True,
        "damages": [
            {
                "id": "d1",
                "description": "dent/scratch on door",
                "acceptable_damage_types": ["dent", "scratch"],
                "expected_part_groups": ["front_door"],
            }
        ],
        "difficulty_tags": ["close_up", "parts_model_zero_parts"],
    },
    "adqval_vehide_17012020_110057image668422": {
        "damage_present": True,
        "damages": [
            {
                "id": "d1",
                "description": "scratched/cracked front lamp",
                "acceptable_damage_types": ["scratch", "crack", "lamp_broken"],
                "expected_part_groups": ["front_light"],
            }
        ],
        "difficulty_tags": ["close_up", "lamp_glass_close_up"],
    },
    "vehide_27102020_150009image94508": {
        "damage_present": True,
        "damages": [
            {
                "id": "d1",
                "description": "shattered rear glass / tailgate area",
                "acceptable_damage_types": ["glass_shatter", "breakage"],
                "expected_part_groups": ["back_glass", "trunk_or_tailgate"],
            }
        ],
        "difficulty_tags": ["close_up", "glass_dominant"],
    },
    "vehide_02012020_135519image932094": {
        "damage_present": True,
        "damages": [
            {
                "id": "d1",
                "description": "dent/glass damage near hood/windshield seam",
                "acceptable_damage_types": ["dent", "glass_shatter", "breakage"],
                "expected_part_groups": ["hood", "front_glass"],
            }
        ],
        "difficulty_tags": ["close_up", "seam_junction"],
    },
}

# Deterministic final holdout: 40 photos not in dev14 (24 independent + 16 existing).
FINAL_INDEPENDENT_QUOTA = 4  # per category
FINAL_EXISTING_IDS = [
    # clean / intact (6)
    "drbimmer_F_Normal_FN_324",
    "drbimmer_R_Normal_RN_234",
    "stanfordcars_test_10",
    "stanfordcars_test_60",
    "stanfordcars_train_0",
    "wikimedia_intact_toyota_corolla_2019",
    # scratch (3)
    "adqval_vehide_06012020_095206image610450",
    "adqval_vehide_07012020_084629image782254",
    "vehide_11012020_145230image276137",
    # dent (2)
    "adqval_vehide_02012020_141737image209389",
    "adqval_vehide_09012020_092011image675854",
    # crack (2)
    "adqval_vehide_16112020_100414image218819",
    "vehide_06012020_113108image505739",
    # glass_shatter (1)
    "adqval_vehide_09032020_140053image395818",
    # lamp_broken / tire_flat close-ups (2)
    "hard_existing_damage_01105",
    "hard_existing_damage_01179",
]


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ANN.mkdir(parents=True, exist_ok=True)
    manual = json.loads(DEV_SOURCE.read_text(encoding="utf-8"))
    fusion_rows = json.loads(FUSION_RESULTS.read_text(encoding="utf-8"))["results"]
    rows_by_id = {r["image_id"]: r for r in fusion_rows}
    new_manifest = {
        x["image_id"]: x for x in json.loads(NEW_MANIFEST.read_text(encoding="utf-8"))
    }
    ind_manifest = {
        x["image_id"]: x for x in json.loads(IND_MANIFEST.read_text(encoding="utf-8"))
    }

    dev_ids = set(manual["images"])
    assert len(dev_ids) == 14, len(dev_ids)
    assert set(DEV_EXTRA) == dev_ids, set(DEV_EXTRA) ^ dev_ids
    dev_images: dict[str, dict] = {}
    for image_id in sorted(dev_ids):
        src = manual["images"][image_id]
        extra = DEV_EXTRA[image_id]
        row = rows_by_id[image_id]
        assert len(extra["damages"]) == len(src["damages"]), image_id
        damages = []
        for d in extra["damages"]:
            damages.append(
                {
                    **d,
                    "visible_damage": True,
                    "notes": src.get("notes", ""),
                }
            )
        dev_images[image_id] = {
            "image_id": image_id,
            "image_path": row["image_path"],
            "split": "dev14",
            "set": row.get("set"),
            "view": src.get("view", ""),
            "visible_parts": list(src.get("visible_parts", [])),
            "damage_present": bool(extra["damage_present"]),
            "damages": damages,
            "difficulty_tags": list(extra["difficulty_tags"]),
            "source_note": "Derived manually from P0.6 manual_annotations.json; no model output used as label.",
        }
    dev_payload = {
        "_meta": {
            "version": "p07.dev.v1",
            "description": (
                "14 manually annotated development photos for P0.7 multimodal benchmark. "
                "Derived manually from P0.6 manual_annotations.json; not model outputs. "
                "Small subset, not exhaustive mask/bbox ground truth, no localization metrics."
            ),
            "count_images": len(dev_images),
            "count_damages": sum(len(v["damages"]) for v in dev_images.values()),
            "clean_images": sorted(
                k for k, v in dev_images.items() if not v["damage_present"]
            ),
            "created_on": "2026-12-26",
        },
        "images": dev_images,
    }
    _write(ANN / "dev_annotations.json", dev_payload)

    # Final holdout selection
    excluded = dev_ids
    by_cat: dict[str, list[dict]] = {}
    for r in fusion_rows:
        if r.get("set") != "independent_48" or r["image_id"] in excluded:
            continue
        by_cat.setdefault(r.get("category") or "unknown", []).append(r)
    final_rows: list[dict] = []
    for cat in sorted(by_cat):
        for r in sorted(by_cat[cat], key=lambda x: x["image_id"])[:FINAL_INDEPENDENT_QUOTA]:
            final_rows.append(r)
    for image_id in FINAL_EXISTING_IDS:
        r = rows_by_id[image_id]
        assert r["image_id"] not in excluded, image_id
        final_rows.append(r)
    assert len(final_rows) == 40, len(final_rows)
    assert len({r["image_id"] for r in final_rows}) == 40
    assert not (set(r["image_id"] for r in final_rows) & excluded)

    manifest_images = []
    template_images = {}
    for r in final_rows:
        image_id = r["image_id"]
        meta = new_manifest.get(image_id) or ind_manifest.get(image_id) or {}
        source = meta.get("source") or meta.get("source_dataset") or r.get("source") or (
            "existing_21 (VehiDE/Stanford Cars/Wikimedia subset; see eval_results)"
        )
        entry = {
            "image_id": image_id,
            "image_path": r["image_path"],
            "split": "final_holdout40",
            "set": r.get("set"),
            "source_dataset": source,
            "source_url": meta.get("source_url"),
            "source_label_only_for_selection": {
                "category": r.get("category"),
                "gt_presence": r.get("gt_presence"),
                "gt_damage_types": r.get("gt_damage_types"),
                "note": "Coarse source dataset label used only to check coverage; NOT the final manual annotation and NOT model output.",
            },
        }
        manifest_images.append(entry)
        template_images[image_id] = {
            "image_id": image_id,
            "image_path": r["image_path"],
            "annotation_status": "pending_manual_review",
            "annotator": "",
            "annotated_on": "",
            "damage_present": None,
            "visible_parts": [],
            "damages": [
                # Example structure to fill manually; leave list empty until reviewed.
            ],
            "difficulty_tags": [],
            "uncertainty_notes": "",
            "notes": "",
        }
    manifest = {
        "_meta": {
            "version": "p07.final_holdout.v1",
            "description": (
                "Reserved 40-photo final comparison set, disjoint from dev14, selected from existing 113 photos. "
                "NOT yet manually annotated: final metrics must not be computed until the annotation template is "
                "completed and annotation_status is 'manually_verified'. No model outputs are included."
            ),
            "count_images": len(manifest_images),
            "created_on": "2026-12-26",
            "selection_policy": (
                "24 independent images (4 per category after excluding dev14) + 16 existing images "
                "covering clean/scratch/dent/crack/glass/lamp/tire-flat. Covers whole cars, close-ups, "
                "multiple damages; human annotator must tag glare/reflections/hard angles when reviewing."
            ),
            "status": "pending_manual_annotation",
            "dev14_excluded_count": len(dev_ids),
        },
        "images": manifest_images,
    }
    _write(ANN / "final_holdout_manifest.json", manifest)
    template = {
        "_meta": {
            "version": "p07.final_holdout.template.v1",
            "status": "pending_manual_annotation",
            "instructions": (
                "Manually inspect each photo and fill damage_present, visible_parts, damages "
                "(id, description, acceptable_damage_types, expected_part_groups), difficulty_tags, "
                "uncertainty_notes and notes. Set annotation_status='manually_verified' for every "
                "image AND _meta.status='manually_verified' only after independent human review. "
                "Never copy CV or Vision LLM outputs as ground truth. Keep this file at "
                "eval_results_multimodal/annotations/final_holdout_annotations_TEMPLATE.json "
                "(the benchmark loads it from this path)."
            ),
            "allowed_acceptable_damage_types": [
                "scratch",
                "dent",
                "crack",
                "glass_shatter",
                "lamp_broken",
                "tire_flat",
                "breakage",
                "crushed",
                "paint_damage",
                "unknown",
            ],
            "expected_part_groups_vocabulary": [
                "front_bumper",
                "back_bumper",
                "hood",
                "front_glass",
                "back_glass",
                "front_light",
                "back_light",
                "front_door",
                "back_door",
                "wheel",
                "mirror",
                "trunk_or_tailgate",
                "fender",
            ],
        },
        "images": template_images,
    }
    _write(ANN / "final_holdout_annotations_TEMPLATE.json", template)
    print(
        f"dev images={len(dev_images)} damages={dev_payload['_meta']['count_damages']} "
        f"final_holdout={len(manifest_images)} (pending_manual_annotation)"
    )


if __name__ == "__main__":
    main()
