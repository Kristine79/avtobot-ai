# P1.2 Repair Cost Engine Report

## Scope
Deterministic repair cost estimation foundation (experimental, flag-off by default). No AI calls, no paid APIs, no production/deploy changes.

## Audit findings
- Reused existing modules: `pricing_foundation/catalog/providers/operations/reference_data/import/market/prep`, `hybrid_contract/pipeline/config`, HITL store.
- No duplicate pricing engine existed; `pricing_prep` remained no-cost placeholder.
- **Data-rights issue (important):** P1.1.1 added real public reference observations with `rights_unconfirmed_local_demo_only` into tracked `python-backend/pricing_reference_data.py` and P111 docs are tracked in git. This was required to populate local reference provider, but reuse rights are not confirmed. 
  - Safe fix (proposed, not history rewrite): move real observations to gitignored local file (e.g. `python-backend/.local/pricing_reference_observations.json`) and load only when present; keep tracked default synthetic-only; keep P111 report as factual record but remove raw dataset from tracked code in a forward commit after legal review. Do NOT rewrite git history.

## Implemented
- `python-backend/repair_cost_engine.py` (Decimal, deterministic).
- `pricing_prep.py` optional integration behind `AVTOBOT_PRICING_ENGINE_ENABLED` (default off). Default `repair_cost` remains null.
- `hybrid_config.py` flag `pricing_engine_enabled()`.
- Tests: `python-backend/test_p12_repair_cost_engine.py`.

## Behavior (factual examples from tests/local runs)
- Scratch front bumper (Москва): FROM_PRICE 10500 RUB (JapAuto) returned as lower bound only; base/high null; final_total null; status partial.
- Breakage with missing part price: REPLACE scenario partial/unavailable, missing_items present, no fake zero total.
- Manual user part price: applied as `PRICED_MANUAL` with `manual_user_price_unverified` reason code.
- Duplicate scratches same door/side: paint deduped (reason code `deduped_repeated_paint_same_part_side`).
- Deterministic: same input => identical output.

## Coverage/explanation
Each line includes damage_id, part, operation, quantity, status, priced/missing reason, price type/bounds, source/provenance. Scenario includes coverage counters and missing_items.

## Limits
- Part prices: 0 confirmed; ECONOMY/STANDARD/OEM return unavailable/no fake differentiation.
- FROM_PRICE has no upper bound; totals not fabricated.
- Hourly rates need confirmed hours (not guessed).
- Hidden/structural damage not included.
- Real reference data rights unconfirmed; local demo only.

## Tests
- `test_p12_repair_cost_engine.py`: 7 passed
- Full `python -m pytest -q`: **237 passed** (baseline 230)

## Browser QA / frontend / perf
- Frontend minimal panel not redesigned; existing block still shows "Стоимость ремонта пока не рассчитана" by default (flag off). No new browser QA run in this step.
- Perf: engine is pure Python/Decimal over small in-memory lists; no GPU/AI/network. Not benchmarked beyond unit tests.

## Readiness for P1.3
Ready for: adding confirmed part-price sources (manual/import/legal), richer operation norms, UI block behind flag, HITL recalc endpoint/versioning polish. Blocked by: part price data rights/availability and legal review of tracked reference observations.
