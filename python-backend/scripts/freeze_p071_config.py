"""Freeze P0.7.1 configuration hashes before manual final-holdout annotation.

Records prompts/schema/code hashes and model/inference parameters so the final
benchmark can be run only with the same frozen configuration.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision_llm_schemas import VerificationResult, VisionAnalysis  # noqa: E402
from vision_prompts import (  # noqa: E402
    SYSTEM_PROMPT,
    VERIFIER_SYSTEM_PROMPT,
    build_analysis_prompt,
    build_verification_prompt,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval_results_multimodal" / "p071_live" / "final_config_freeze.json"


def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    c = {
        "cv_findings": [{"label": "dent", "primary_part": "hood"}],
        "cv_parts": [{"label": "front_bumper"}],
    }
    prompts = {
        "system": SYSTEM_PROMPT,
        "verifier_system": VERIFIER_SYSTEM_PROMPT,
        "mode_B": build_analysis_prompt("B"),
        "mode_C_template": build_analysis_prompt("C", cv_context=c),
        "mode_D_template": build_analysis_prompt(
            "D", cv_context=c, crop_labels=["cv_finding_0_crop"]
        ),
        "mode_E_template": build_verification_prompt(
            [{"candidate_id": "c0", "cv_label": "dent", "primary_part": "hood"}],
            crop_labels=["candidate_c0_crop"],
        ),
    }
    frozen = {
        "version": "p071.final_config_freeze.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "final_split": "final_holdout40",
        "annotation_requirement": (
            "Do not run final benchmark until final_holdout_annotations_TEMPLATE.json "
            "has _meta.status='manually_verified' and annotation_status='manually_verified' "
            "for all 40 images."
        ),
        "models": {
            "flash": "gemini-3.8-flash",
            "flash_lite": "gemini-3.5-flash-lite",
        },
        "modes": {
            "A": "existing CV pipeline Fusion C + Car Parts + Damage Mapping",
            "B": "Vision LLM only (no CV)",
            "C": "Vision LLM + CV JSON",
            "D": "Vision LLM + CV JSON + up to 4 crops",
            "E": "Vision LLM verifier only for ambiguous CV candidates",
        },
        "parameters": {
            "temperature": 0.0,
            "max_output_tokens": 2048,
            "timeout_s": 90.0,
            "max_retries_live": 1,
            "rate_limit_interval_s": 8.0,
            "retry_rate_limit": False,
            "max_image_side_px": 1024,
            "max_image_bytes": 1500000,
            "max_crops_per_image": 4,
            "max_crop_side_px": 768,
            "budget_rub": 0,
            "paid_fallback_allowed": False,
            "repair_cost_implemented": False,
        },
        "hashes": {
            "prompts_sha256": {k: sha_text(v) for k, v in prompts.items()},
            "VisionAnalysis_schema_sha256": sha_text(
                json.dumps(VisionAnalysis.model_json_schema(), sort_keys=True, ensure_ascii=False)
            ),
            "VerificationResult_schema_sha256": sha_text(
                json.dumps(VerificationResult.model_json_schema(), sort_keys=True, ensure_ascii=False)
            ),
            "files_sha256": {
                name: sha_file(ROOT / name)
                for name in (
                    "vision_prompts.py",
                    "vision_llm_schemas.py",
                    "vision_llm_providers.py",
                    "multimodal_guard.py",
                    "multimodal_benchmark.py",
                    "scripts/run_p071_live.py",
                )
            },
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen config saved: {OUT.relative_to(ROOT)}")
    print("schema hashes:", frozen["hashes"]["VisionAnalysis_schema_sha256"][:16], frozen["hashes"]["VerificationResult_schema_sha256"][:16])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
