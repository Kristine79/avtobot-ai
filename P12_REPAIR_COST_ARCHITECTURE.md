# P1.2 Repair Cost Engine Architecture

## Module
- `python-backend/repair_cost_engine.py` — deterministic engine (`p12.repair_cost_engine.v1`).
- Feature flag: `AVTOBOT_PRICING_ENGINE_ENABLED=0` by default (`hybrid_config.py`).
- Integration: `pricing_prep.py` attaches `repair_cost_estimate` only when flag is enabled; default response unchanged (`repair_cost=null`).

## Inputs
- final assessment (photos/findings after HITL), vehicle identity, region/city.
- optional manual prices (user-provided, unverified).
- local reference provider (`pricing_reference_data`).

## Pipeline
1. Collect non-rejected damages from primary/additional/conflicts.
2. Resolve candidate operations via `pricing_operations.suggest_operations_for_damage()`.
3. Apply double-counting guardrails (`apply_double_counting_guardrails`).
4. Build REPAIR / REPLACE scenario lines.
5. Resolve price per line: manual price first, else local reference provider by operation+part+region.
6. Compute bounds with Decimal (`0.01` quantize). No float money.
7. Return partial/unavailable/diagnostic statuses; never fabricate totals.

## Price semantics
- FIXED_PRICE: fixed observation (not final service guarantee).
- RANGE_PRICE: low/high known, base=null (no midpoint guess).
- FROM_PRICE / HOURLY_FROM_PRICE: lower bound only, high=null.
- Missing: price=null/missing item.

## Outputs
- `repair_vs_replace` scenarios (REPAIR/REPLACE) with lines, coverage, missing_items, known_subtotal, final_total=null when uncertain.
- `quality_scenarios` ECONOMY/STANDARD/OEM returned as unavailable when no part-price data (no fake differentiation).
- `double_counting_guardrails` reason codes/rules/alternatives.
- limitations + provenance per priced line.

## Safety
- No LLM prices. No scraping. No paid APIs.
- No hidden damage included.
- Manual prices marked `user_provided_unverified`.
- Synthetic/reference separation preserved.
