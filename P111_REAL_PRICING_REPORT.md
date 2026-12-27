# P1.1.1 Real Pricing Data Acquisition & Reference Provider Validation

## What was done
- Added a small real public reference observation dataset into existing `pricing_reference_data.py` (no architecture rewrite).
- Kept synthetic fixtures separate (`demo_only`).
- Extended provider matching safely for canonical parts (`sill`, `quarter_panel`, `body_shell`, `trunk_lid` alias) and unknown-part candidates.
- Added safe manual import module `pricing_import.py` (CSV/JSON, validation, dry-run, dedupe, provenance preservation).
- Updated tests; full pytest green.

## Real data added
- Sources: 4 (JapAuto Москва, 54КузовНСК Новосибирск, Авторама Калуга, Цех 40 Калуга)
- Real observation records: 44
- Synthetic fixtures: 6 (unchanged, isolated)
- Regions covered: Москва, Калуга, Новосибирск
- Parts pricing records (OEM/aftermarket/used): **0** (no confirmed part-offer dataset added in this step)
- Labor/material/reference operation records: 44

## Verification / provenance
- 54КузовНСК, Авторама, Цех 40: public price pages web-fetched in this run; observed values recorded as reference observations.
- JapAuto: page URL fetched in this run, but full price table was not fully visible in truncated fetch output; numeric values included from user-provided external web-research context (ChatGPT, 27.12.2026) and marked `partially_verified...`.
- No claim of independent full-site verification beyond fetched pages.
- All records carry `verification_method`, `verification_status`, `legal_status`, `observed_at`, `source_url`, `price_type`, `materials_included`.

## Legal/safety handling
- `legal_status`: `public_reference_observation_rights_unconfirmed_local_demo_only` for real observations.
- Not treated as binding offers / not public offer where site states so.
- No scraping/captcha bypass/paid APIs/new AI requests.
- No restricted dataset published beyond small factual reference observations with provenance.

## LocalReferenceProvider factual query results
(offline, `default_reference_records(include_synthetic=False)`)

1. **Москва + покраска бампера** (`labor`, region=Москва, operation=paint_element, canonical_part=front_bumper)
   - status=ok, count=1, freshness=reference_only
   - `real-japauto-paint-bumper` FROM_PRICE min=10500 max=None materials=unknown

2. **Калуга + покраска крыла (fender, any operation)** (`labor`, region=Калуга, canonical_part=fender)
   - status=ok, count=6, freshness=reference_only
   - includes `real-autorama-paint-new-removable-front-fender` RANGE_PRICE 11000-13500 materials=unknown op=paint_element_new_part
   - also includes dent/body repair/generic standard-element candidates (applicability must be checked)

3. **Калуга + материалы** (`material`, region=Калуга)
   - status=ok, count=2, freshness=reference_only
   - `real-ceh40-materials-standard` FROM_PRICE min=1000 materials=True
   - `real-ceh40-materials-hood-roof` FROM_PRICE min=1500 materials=True

4. **Новосибирск + покраска двери (bundled full)** (`labor`, city=Новосибирск, operation=paint_element_bundled, canonical_part=front_door)
   - status=ok, count=1, freshness=reference_only
   - `real-54kuzovnsk-paint-door-full` FROM_PRICE min=15000 materials=unknown bundled=True

5. **Москва + отсутствующая цена (roof part)** (`part`, region=Москва, canonical_part=roof)
   - status=unavailable, count=0, freshness=unavailable (no fake zero)

## Semantics checks
- FROM_PRICE kept as lower bound (`price_min` set, `price_max` None) — not converted to average/final.
- RANGE_PRICE keeps min/max.
- Bundled price (JapAuto one-element bundled) kept separate from per-element paint prices; bundled_includes present.
- Unknown materials remain `unknown` (not assumed included).

## Additional sources check (limited)
- RSA calculator page fetch: transport/SSL error in this environment (no structured data confirmed).
- BSTCRM normohours URL (`/handbook/normohours`): 404 in this run.
- Avtopiter Camry XV70 specific offers: not fetched/confirmed in this step (no scraping). **Blocker:** needs careful manual/allowed capture with provenance and rights check.

## Tests
- `python -m pytest -q test_p11_pricing.py` → 21 passed
- `python -m pytest -q test_p111_real_pricing.py` → 6 passed
- Full `python -m pytest -q` → **230 passed** (baseline 224)

## Files changed/added
- Updated: `pricing_reference_data.py`, `pricing_providers.py`, `pricing_catalog.py`, `test_p11_pricing.py`
- Added: `pricing_import.py`, `test_p111_real_pricing.py`, `P111_REAL_PRICING_REPORT.md`, `P111_REFERENCE_DATA_REGISTER.md`, `P111_LEARNING_JOURNAL.md`

## Remaining limitations / next
- No confirmed parts price dataset yet (OEM/aftermarket/used offers).
- JapAuto numeric rows need full page table capture evidence for stronger verification.
- Need explicit rights decision before any production/public reuse.
- P1.2 (repair cost engine) not started.
