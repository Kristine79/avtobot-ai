"""Download a disjoint external holdout set (48 DrBimmer photos).

The set is used ONLY for final evaluation; thresholds are not tuned on it.
Existing 65 development images are checked by id and SHA-256 to prevent overlap.
"""

from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval_results_independent"
IMG_DIR = OUT / "images"
MANIFEST_PATH = OUT / "manifest.json"

BASE = "https://huggingface.co/datasets/DrBimmer/comprehensive-car-damage/resolve/main"
CATEGORIES = [
    ("F_Normal", "FN", "no_damage", ""),
    ("R_Normal", "RN", "no_damage", ""),
    ("F_Crushed", "FC", "damage", "crushed"),
    ("R_Crushed", "RC", "damage", "crushed"),
    ("F_Breakage", "FB", "damage", "breakage"),
    ("R_Breakage", "RB", "damage", "breakage"),
]
PER_CATEGORY = 8


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def existing_dataset_hashes() -> tuple[set[str], set[str]]:
    hashes: set[str] = set()
    ids: set[str] = set()
    for folder in ("eval_results/images", "eval_results_new/images"):
        for path in (ROOT / folder).glob("*"):
            if path.is_file():
                ids.add(path.stem)
                hashes.add(sha256_bytes(path.read_bytes()))
    manifest = json.loads((ROOT / "eval_results_new/manifest.json").read_text(encoding="utf-8"))
    ids.update(str(item.get("image_id", "")) for item in manifest)
    # Remember original DrBimmer files already used in the 65-image set.
    for item in manifest:
        url = str(item.get("source_url", ""))
        marker = "/resolve/main/"
        if marker in url:
            rel = urllib.parse.unquote(url.split(marker, 1)[1])
            ids.add(rel)
            ids.add(f"drbimmer_{rel.replace('/', '_').replace('.jpg', '')}")
    return hashes, ids


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "avtobot-p05-research"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def main() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    existing_hashes, existing_ids = existing_dataset_hashes()
    manifest: list[dict] = []

    for folder, prefix, presence, damage_types in CATEGORIES:
        tree_url = (
            "https://huggingface.co/api/datasets/DrBimmer/comprehensive-car-damage"
            f"/tree/main/{folder}"
        )
        tree = fetch_json(tree_url)
        filenames = sorted(
            (entry["path"] for entry in tree if entry.get("type") == "file" and entry["path"].endswith(".jpg")),
            key=lambda p: int(Path(p).stem.split("_")[-1]),
        )
        taken = 0
        for rel in filenames:
            image_id = f"ind_{Path(rel).stem}"
            if (
                image_id in existing_ids
                or rel in existing_ids
                or f"drbimmer_{rel.replace('/', '_').replace('.jpg', '')}" in existing_ids
            ):
                continue
            url = f"{BASE}/{urllib.parse.quote(rel)}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "avtobot-p05-research"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
            except Exception as exc:
                print("skip_download", image_id, type(exc).__name__)
                continue
            digest = sha256_bytes(data)
            if digest in existing_hashes:
                print("skip_duplicate_hash", image_id)
                continue
            path = IMG_DIR / f"{image_id}.jpg"
            path.write_bytes(data)
            manifest.append(
                {
                    "image_id": image_id,
                    "image_path": f"eval_results_independent/images/{image_id}.jpg",
                    "source": "DrBimmer/comprehensive-car-damage (HF dataset, MIT, coarse manual class label)",
                    "source_url": url,
                    "source_file": rel,
                    "gt_damage_types": damage_types,
                    "gt_presence": presence,
                    "gt_reliability": "coarse_manual_dataset_label",
                    "independence": (
                        "disjoint external dataset (not CarDD/VehiDE) by id and SHA-256; "
                        "not used for tuning; overlap with model training not confirmable"
                    ),
                    "category": folder,
                    "sha256": digest,
                    "bytes": len(data),
                }
            )
            existing_hashes.add(digest)
            existing_ids.add(image_id)
            taken += 1
            if taken >= PER_CATEGORY:
                break
        print(folder, taken, flush=True)

    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TOTAL", len(manifest), "presence", {
        "no_damage": sum(1 for m in manifest if m["gt_presence"] == "no_damage"),
        "damage": sum(1 for m in manifest if m["gt_presence"] == "damage"),
    })


if __name__ == "__main__":
    main()
