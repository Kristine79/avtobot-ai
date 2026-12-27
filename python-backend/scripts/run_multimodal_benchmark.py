"""Run P0.7 multimodal benchmark modes A-E.

Examples:
  # Real CV baseline only (no API key, no network):
  python scripts/run_multimodal_benchmark.py --modes A --split dev

  # Offline plumbing self-test (NOT model quality):
  python scripts/run_multimodal_benchmark.py --provider mock --model mock-offline-v1 \
      --modes A,B,C,D,E --split dev --overwrite

  # Live free-tier run AFTER creating a fresh key in a P07_* env var:
  $env:P07_GEMINI_API_KEY = "<new key>"
  python scripts/run_multimodal_benchmark.py --provider gemini \
      --model gemini-3.5-flash-lite --modes A,B,C,D,E --split dev

The script refuses legacy key env names (GEMINI_API_KEY etc.) and refuses
non-free / unknown models. It never enables paid fallbacks.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from multimodal_benchmark import (  # noqa: E402
    OUT_DIR,
    FinalAnnotationsNotReadyError,
    analyze_cv_anchoring,
    evaluate_mode_a,
    load_annotations_for_split,
    load_json,
    load_rows,
    run_mode_live,
    summarize_run_payload,
    write_json,
)
from vision_llm_providers import (  # noqa: E402
    VisionProviderError,
    create_provider,
)


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")[:100] or "model"


def _default_out_dir(provider: str, model: str, split: str, is_mock: bool) -> Path:
    if is_mock:
        return OUT_DIR / "self_test" / f"{split}_{provider}_{_safe_name(model)}"
    return OUT_DIR / "runs" / split / f"{provider}_{_safe_name(model)}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AvtoBot P0.7 multimodal benchmark runner")
    parser.add_argument("--provider", default="mock", choices=["gemini", "openrouter", "mock"])
    parser.add_argument("--model", default="mock-offline-v1")
    parser.add_argument(
        "--modes",
        default="A,B,C,D,E",
        help="Comma-separated subset of A,B,C,D,E (default all)",
    )
    parser.add_argument("--split", default="dev", choices=["dev", "final"])
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="Fresh env var name starting with P07_ (defaults: P07_GEMINI_API_KEY / P07_OPENROUTER_API_KEY)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max images (probe/partial run)")
    parser.add_argument("--max-crops", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument(
        "--rate-limit-interval",
        type=float,
        default=None,
        help="Seconds between requests. Defaults: gemini=6.5, openrouter=3.2, mock=0",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    modes = [m.strip().upper() for m in args.modes.split(",") if m.strip()]
    if not modes or any(m not in {"A", "B", "C", "D", "E"} for m in modes):
        print("Invalid --modes; use subset of A,B,C,D,E", file=sys.stderr)
        return 2
    if len(set(modes)) != len(modes):
        print("Duplicate modes requested", file=sys.stderr)
        return 2

    try:
        annotations = load_annotations_for_split(args.split)
    except FinalAnnotationsNotReadyError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        print(
            "Final holdout annotations are not manually verified. "
            "Complete eval_results_multimodal/annotations/final_holdout_annotations_TEMPLATE.json "
            "by manual image review first (do not copy model outputs).",
            file=sys.stderr,
        )
        return 3

    rows = load_rows()
    is_mock = args.provider == "mock" and any(m != "A" for m in modes)
    if args.output_dir:
        out_dir = Path(args.output_dir)
    elif modes == ["A"]:
        out_dir = OUT_DIR / "baseline" / f"{args.split}_cv_pipeline"
    else:
        out_dir = _default_out_dir(args.provider, args.model, args.split, is_mock)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Guard against accidentally overwriting expensive live results.
    mode_files = {
        "A": out_dir / "mode_A.json",
        "B": out_dir / "mode_B.json",
        "C": out_dir / "mode_C.json",
        "D": out_dir / "mode_D.json",
        "E": out_dir / "mode_E.json",
    }
    existing = [str(mode_files[m]) for m in modes if mode_files[m].exists()]
    if existing and not args.overwrite:
        print(
            "Refusing to overwrite existing result files without --overwrite:\n  "
            + "\n  ".join(existing),
            file=sys.stderr,
        )
        return 4

    summaries: dict[str, dict] = {}
    payloads: dict[str, dict] = {}
    exit_code = 0

    if "A" in modes:
        mode_a = evaluate_mode_a(annotations, rows, split=args.split)
        mode_a_payload = {
            "run_meta": {
                "version": "p07.run.v1",
                "split": args.split,
                "mode": "A",
                "provider": "cv_pipeline",
                "model_id": "fusion:C+car_parts_seg+damage_mapper",
                "is_mock": False,
                "quality_claim": "experimental_small_dev_sample",
                "source": "eval_results_parts_mapping/results.json",
            },
            "mode_result": mode_a,
            "accounting": {
                "provider": "cv_pipeline",
                "attempts": 0,
                "successful_calls": 0,
                "failed_calls": 0,
                "api_requests": 0,
                "tokens": None,
            },
            "results": mode_a["per_image"],
        }
        write_json(mode_files["A"], mode_a_payload)
        payloads["A"] = mode_a_payload
        summaries["A"] = {
            "mode": "A",
            "metrics": mode_a["metrics"],
            "aborted_reason": None,
            "run_meta": mode_a_payload["run_meta"],
        }
        m = mode_a["metrics"]
        print(
            f"[A] images={m['images_valid_for_metrics']}/{m['images_total']} "
            f"TP/FP/TN/FN={m['image_level']['TP']}/{m['image_level']['FP']}/"
            f"{m['image_level']['TN']}/{m['image_level']['FN']} "
            f"P={m['image_level']['precision']} R={m['image_level']['recall']} "
            f"F1={m['image_level']['f1']}",
            flush=True,
        )

    live_modes = [m for m in modes if m != "A"]
    for mode in live_modes:
        rate_interval = args.rate_limit_interval
        if rate_interval is None:
            rate_interval = 0.0 if is_mock else (6.5 if args.provider == "gemini" else 3.2)
        try:
            provider = create_provider(
                args.provider,
                args.model,
                api_key_env=args.api_key_env,
                timeout_s=args.timeout,
                max_retries=args.max_retries,
                rate_limit_interval_s=rate_interval,
            )
        except VisionProviderError as exc:
            print(f"PROVIDER CONFIG ERROR: {exc}", file=sys.stderr)
            return 5

        print(
            f"[{mode}] provider={provider.provider_name} model={provider.model_id} "
            f"is_mock={provider.is_mock} images={args.limit or len(annotations['images'])}",
            flush=True,
        )
        payload = run_mode_live(
            provider,
            mode,
            annotations,
            rows,
            split=args.split,
            max_images=args.limit,
            max_crops=args.max_crops,
            output_path=mode_files[mode],
            verbose=args.verbose,
        )
        summary = summarize_run_payload(payload, annotations)
        payloads[mode] = payload
        summaries[mode] = summary
        write_json(mode_files[mode], payload)
        if mode == "E":
            mm = summary["metrics"]
            print(
                f"[E] skipped={mm['images_skipped_no_ambiguous_candidates']} "
                f"api_requests={mm['api_requests']} errors={mm['errors']} "
                f"candidates={mm['candidate_verification']['candidates_total']}",
                flush=True,
            )
        else:
            mm = summary["metrics"]
            il = mm["image_level"]
            print(
                f"[{mode}] valid={mm['images_valid_for_metrics']}/{mm['images_total']} "
                f"TP/FP/TN/FN={il['TP']}/{il['FP']}/{il['TN']}/{il['FN']} "
                f"P={il['precision']} R={il['recall']} F1={il['f1']} "
                f"valid_schema_rate={mm['validity']['valid_schema_rate']} "
                f"api_requests={mm['validity']['api_requests']}",
                flush=True,
            )
        if payload.get("aborted_reason"):
            print(f"[{mode}] {payload['aborted_reason']}", file=sys.stderr)
            exit_code = 6
            break

    combined = {
        "benchmark": "P0.7 multimodal AI benchmark",
        "split": args.split,
        "provider": args.provider,
        "model_id": args.model,
        "is_mock": is_mock,
        "quality_claim": (
            "none_offline_self_test_only" if is_mock else "experimental_live_run"
        ),
        "disclaimer": (
            "No repair cost. Confidence/certainty are not calibrated probabilities. "
            "Agreement between models is not proof of correctness. "
            "Mode B is an independent baseline without CV input."
        ),
        "mode_summaries": summaries,
    }
    if all(m in payloads for m in ("B", "C", "D")):
        combined["cv_anchoring_analysis"] = analyze_cv_anchoring(
            annotations, rows, {m: payloads[m] for m in ("B", "C", "D")}
        )
    elif any(m in payloads for m in ("B", "C", "D")):
        combined["cv_anchoring_analysis"] = analyze_cv_anchoring(
            annotations,
            rows,
            {m: payloads[m] for m in ("B", "C", "D") if m in payloads},
        )
    write_json(out_dir / "summary.json", combined)
    print(f"Saved: {out_dir / 'summary.json'}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
