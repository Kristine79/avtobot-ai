# P1.2 Learning Journal

## Deterministic pricing engine
Same input + same price snapshot => same output. No randomness, no LLM. This makes results testable and auditable.

## Separation of AI and business logic
CV/LLM detect damage candidates; pricing engine applies business rules to confirmed data only. AI never "makes up" money numbers.

## Operation resolver
Damage type + part => candidate operations (repair/paint/replace/diagnostic). It suggests options, not final decisions.

## Interval arithmetic
Prices can be fixed, range, or from-only. We keep low/base/high bounds; unknown bounds stay null. We never invent upper bound or midpoint.

## Partial estimation
When part price is missing, we return known subtotal pieces + missing_items + status PARTIAL/UNAVAILABLE. We do not present partial as final total.

## Provenance
Every priced line carries source URL/date/freshness/legal status/record id so a number can be traced.

## Double counting
Dedup same-part paint/remove-install; repair vs replace are alternatives; bundled prices must not be added to included items.

## Decimal
Money uses `Decimal` quantized to 0.01 RUB, not float, to avoid binary rounding errors.

## Feature flags
Pricing engine is behind `AVTOBOT_PRICING_ENGINE_ENABLED` (default off). Production/legacy behavior unchanged.

## Interview phrasing
"I implemented a deterministic repair-cost engine separated from AI detection. It resolves damage into operation candidates, prices them from provenance-tagged references with Decimal interval arithmetic, and returns partial estimates when data is missing instead of fabricating totals."
