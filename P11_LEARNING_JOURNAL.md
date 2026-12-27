# P1.1 Learning Journal

## What was built
P1.1 adds a pricing foundation layer: source register, vehicle identity extension, part catalog/applicability, provider interfaces, offline reference provider, repair operation catalog, double-counting guardrails, freshness/fallback, and market-value contract. No final repair price is calculated.

## Key concepts (simple)

### OEM vs aftermarket vs used
- **OEM new**: original manufacturer part (usually best fit, often higher price).
- **Aftermarket new**: non-OEM compatible part (can be cheaper, quality/fit varies).
- **Used OEM/other**: used part (can be cheaper, but condition/risk varies; not always cheaper).

### Why one part is not one price
The same “bumper” can differ by make/model/generation/restyle/year/trim, parking sensors/cameras, market, condition, and supplier. So we store applicability evidence and never guess fitment.

### Provider architecture
A provider is a small adapter with one job (parts/labor/materials/market). The app asks providers through a common interface. If a provider is not configured, it returns `not_configured` (not fake data).

### Provenance
Every price record must carry where it came from (`source`, `source_url`), when (`observed_at`), region/currency, and applicability/availability notes. Without provenance, a number is not trustworthy.

### Freshness and fallback
Prices age. We mark records as `fresh`, `stale`, `reference_only`, `demo_only`, or `unavailable`.
Fallback order: official live provider -> fresh cache -> reference provider -> offline portfolio data -> unavailable. We never hide age.

### Regional pricing
Labor and paint rates vary by city/region and service segment. We store region/city and service category; we do not invent regional coefficients or compare unlike service bundles.

### Double-counting protection
Common mistakes: charging full paint for every scratch on one panel, charging remove/install multiple times, summing repair+replacement as if both happen, or adding included materials on top of a bundled “turnkey” price. Guardrails emit reason codes.

### Why LLM must not invent prices
LLMs can sound confident but fabricate numbers. Prices affect money decisions; fabricated prices create legal/trust risk. The system must use sourced records or return unavailable.

## Interview-ready explanation
“I built a pricing foundation that separates damage detection from pricing. The model detects damage candidates; the pricing layer only works with sourced data. Each quote keeps provenance, freshness, region, and applicability. Unconfigured providers return `not_configured`, missing data stays unavailable, and guardrails prevent double-counting. This makes the system auditable and safe to extend with real APIs later.”
