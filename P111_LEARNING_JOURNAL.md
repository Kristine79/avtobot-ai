# P1.1.1 Learning Journal

## What changed
P1.1.1 moved the pricing foundation from "0 real records" to a small, auditable set of real public reference observations (44 records) while keeping synthetic fixtures separate.

## Key lessons

### Reference price vs live offer
A reference price is an observed public pricelist value used for orientation. A live offer is an actual sellable/booking offer at a specific moment with confirmed availability/terms. Our records are reference observations only.

### Starting ("от") vs fixed vs range
- `FROM_PRICE` means "starts at" — only a lower bound is known. It must never be shown as average or final.
- `FIXED_PRICE` is one explicit price.
- `RANGE_PRICE` gives min/max explicitly.
Using FROM as a final number would systematically underquote.

### Bundled price
A bundled price can include prep/paint/materials/polish/remove-install. Adding materials or labor again would double-count. We store `bundled` and `bundled_includes` and keep bundled rows separate.

### Verified observation
A verified observation needs source URL, observation date, and evidence/provenance. In this run 3 sources were web-fetched and values observed; JapAuto URL was fetched but numeric table capture was partial in output, so it is marked partially verified with external-research provenance.

### Why not commit restricted datasets
Price lists may have reuse/rights limits. We store only small factual observations with provenance and mark `rights_unconfirmed_local_demo_only`; no mass copy/scrape.

## Interview phrasing
"I extended the pricing foundation with a small provenance-first reference dataset. Each record keeps source URL, observation date, verification method, legal status, and price semantics (`from`/fixed/range). I separated synthetic fixtures, prevented bundled double-counting, and validated the local reference provider with real queries before touching any cost engine."
