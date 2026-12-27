# P1.2.1 Learning Journal

## Separation of business logic and UI
Pricing math stays in Python engine; UI only renders returned contract and collects user input. This avoids duplicated rules.

## API contracts
Endpoints return explicit status/estimate/manual-price objects; ownership token required. Manual price is marked user-provided/unverified.

## Data isolation / forward-fix
Restricted reference observations were removed from tracked code and moved to local gitignored JSON. Forward-fix cleans current version but does not erase old git history (history rewrite needs owner-approved separate process).

## Ownership/idempotency
Assessment token gates read/write. Manual price upsert uses manual_price_id to avoid duplicates.

## End-to-end testing
P1.2.1 added backend wiring but full browser E2E/manual-price UX still needs completion.

## Interview phrasing
"I separated pricing logic from UI, exposed it behind a feature flag and ownership-checked API, and applied a forward-fix to remove rights-unconfirmed reference data from tracked code while keeping local demo capability."
