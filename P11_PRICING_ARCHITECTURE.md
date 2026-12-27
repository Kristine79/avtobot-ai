# P1.1 Pricing Architecture

## Goal
Build a safe pricing data foundation for AvtoBot AI (P1.1) without calculating final repair cost, without paid APIs, and without inventing prices.

## Components

- `python-backend/pricing_foundation.py` — source register, freshness/status types, source lookup.
- `python-backend/pricing_catalog.py` — canonical part taxonomy bridge, article/OEM normalization, applicability checks.
- `python-backend/pricing_providers.py` — provider interfaces (`PartPriceProvider`, `LaborPriceProvider`, `MaterialPriceProvider`, `MarketValueProvider`), `NotConfiguredProvider`, `LocalReferenceProvider`, registry/fallback.
- `python-backend/pricing_operations.py` — operation catalog, conservative operation suggestions, double-counting guardrails, bundled-price guard.
- `python-backend/pricing_reference_data.py` — verified real records (currently empty in this run) + synthetic fixtures (explicitly marked `demo_only`).
- `python-backend/pricing_market.py` — market-value/comparable contract (`UNDAMAGED_COMPARABLES`, `DAMAGED_COMPARABLES`, `EXTERNAL_VALUATION_API`, `MANUAL_REFERENCE`).
- `python-backend/pricing_prep.py` — P1.0-compatible pricing prep enriched with P1.1 additive foundation fields.
- `python-backend/hybrid_contract.py` — backward-compatible `VehicleInfoInput` extension (make/model/generation/restyle/year/trim/engine/power_hp/transmission/drive/body/mileage/region/city/vin + legacy `modification`).

## Data Flow

1. Hybrid assessment produces confirmed/uncertain damage candidates (P1.0).
2. `build_pricing_prep()` normalizes parts and creates coarse assumed operations (no money, no norm-hours).
3. Operation plan draft is passed through double-counting guardrails.
4. Pricing foundation attaches:
   - source register status,
   - freshness/fallback policy,
   - scenario contract (`ECONOMY/STANDARD/OEM`, not computed),
   - market-value contract (not computed).
5. Future P1.2+ can resolve prices via providers:
   official live provider -> fresh cache -> reference provider -> offline portfolio data -> unavailable.

## Provider Contract (per record)
Each price record carries: source, source_url, observed_at, region, currency, price/range, condition, quality tier, freshness, legal_status, applicability, availability, notes.

Missing price is represented as unavailable/missing, never as `0`.

## Double-counting Rules
- Multiple scratches on same part/side do not create multiple full paint operations.
- Remove/install is counted once per part/side.
- Repair and replacement are alternatives (requires inspection/decision).
- Bundled/turnkey price excludes included labor/material lines.
- Same part seen on multiple photos is not auto-counted as multiple parts.

## Safety
- No LLM price invention.
- No scraping/CAPTCHA bypass.
- No paid API calls.
- No final repair cost calculation.
- Synthetic data is isolated and labeled.
