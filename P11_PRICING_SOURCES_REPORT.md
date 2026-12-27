# P1.1 Pricing Sources Report

## Summary
P1.1 adds a pricing data foundation for AvtoBot AI without implementing final repair-cost calculation, without paid APIs, and without scraping.

## Implemented
- Source register (6 sources): RSA, ROSSKO, ZZap, Avtopiter, auto.ru, Drom.
- Provider interfaces: part/labor/material/market + `not_configured` providers + local offline reference provider.
- Vehicle identity extension (backward compatible): make/model/generation/restyle/year/trim/engine/power_hp/transmission/drive/body/mileage/region/city/vin (+legacy modification).
- Parts catalog bridge: canonical parts, raw aliases, OEM/article normalization, applicability evidence (confirmed/likely/unknown/mismatch).
- Repair operations catalog + conservative suggestions + double-counting guardrails.
- Market value contract with basis guardrails (no double subtraction when basis is damaged comparables).
- Freshness/fallback contract: fresh/stale/unavailable/reference_only/demo_only.
- P1.0 `pricing_prep` compatibility preserved; additive P1.1 foundation fields added.

## Real source availability (confirmed)
Documentation/public pages exist for ROSSKO, ZZap, auto.ru, Avtopiter, Drom, RSA. Public free programmatic access was **not confirmed** in this run.

## Confirmed real reference prices
**0 confirmed real price records** were added to machine-readable reference dataset in this run.

Reason: candidate public price pages could not be programmatically re-verified from this environment (fetch/transport errors) and the task requires confirmation before inclusion. Unverified examples are listed below for follow-up only.

## Unverified public examples (NOT in dataset, NOT confirmed)
From prior research (must be manually re-verified before use):
- Moscow (JapAuto): body labor hour from 2000 RUB; bumper paint from 10500 RUB; hood paint from 12000 RUB; door/fender paint from 9000 RUB.
- Saint Petersburg (Aksell): front bumper repair from 3800 RUB; replacement operation 10700 RUB; painting 13000 RUB.
- Novosibirsk (54KuzovNSK): bumper paint from 15000 RUB; front fender from 14000 RUB; door from 15000 RUB.
- Kaluga (Avtorama): new removable fender paint 11000–13500 RUB; dent repair from 3500 RUB.
- Kaluga (Ceh40): standard element paint from 4500 RUB; materials from 1000 RUB.
- Avtopiter: Toyota Camry XV70 part offers observed in OEM/aftermarket/used categories (specific offers need capture/verification).

## Reference dataset
- Verified real records: 0
- Synthetic fixtures: 6 (`pricing_reference_data.synthetic_reference_records()`), clearly marked `synthetic_fixture` / `demo_only`.

## API provider status
- ROSSKO: not_configured (official API exists, access/terms not confirmed).
- ZZap: not_configured (API key/limits/terms required).
- Avtopiter: not_configured (web-service access not confirmed).
- auto.ru: not_configured (partner access required).
- Drom: not_configured (automation access not confirmed).
- RSA: reference_only (no public programmatic API confirmed).

## Legal / compliance limits
- No scraping/crawling/CAPTCHA bypass.
- No paid services used.
- Docs availability is not proof of free/commercial rights.
- Mirror license is not proof of original data rights.
- Unverified prices are excluded from dataset.

## Tests
- `python-backend/.venv/Scripts/python.exe -m pytest -q test_p11_pricing.py` → **21 passed**
- Full: `python-backend/.venv/Scripts/python.exe -m pytest -q` → **224 passed** (baseline was 203)
- TypeScript not changed; no typecheck/build required.

## P1.2 recommendations
1. Manually verify 5-10 public price pages (screenshot/PDF evidence + date/region/scope) before adding real reference rows.
2. Add cache layer with observed_at/freshness TTL and provenance display.
3. Implement provider adapters only after legal access confirmation (ROSSKO/ZZap/autopiter/auto.ru).
4. Add scenario estimator (ECONOMY/STANDARD/OEM) using only sourced records + explicit uncertainty.
5. Add UI labels for freshness/reference/demo and “not a final quote”.
