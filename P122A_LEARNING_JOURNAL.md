# P1.2.2.A Learning Journal

## Why the UI uses a dedicated GET /pricing endpoint
AI evidence and the HITL final snapshot are immutable inputs; manual prices live beside them in the assessment store. Recomputing the estimate from `GET /v3/assessment/{id}/pricing` with the stored `manual_prices` keeps the snapshot untouched and avoids stale pricing-prep data from `compute_final`. The browser never computes prices itself — it only renders the returned breakdown, statuses, sources and warnings.

## Frontend ↔ API contract
- Express proxy keeps the Python API key server-side and forwards only fixed `/v3` routes plus the browser's `X-Assessment-Token`.
- `POST /manual-price` is an upsert keyed by `manual_price_id`; edit keeps the ID, so no duplicate rows appear.
- `DELETE /manual-price/{id}` removes the record; a missing ID is a controlled 422, not a 500.
- After every mutation the UI re-fetches GET pricing instead of patching local state, so the displayed totals always match the engine output.

## Honest bounds and a bug found in browser QA
Summing bounds across mixed price types is subtle. A FROM_PRICE line has only a lower bound; a FIXED line has low=base=high. Summing lows and highs independently produced an inverted range (`20 000 ₽ – 5 000 ₽`) when both types were present. Fix: only report a sum bound if every priced line carries that bound; otherwise fall back to a lower bound (`от X ₽`). The UI also defensively avoids printing an inverted range. Lesson: nullable bounds are not independent columns; they describe one interval and must stay semantically coherent after aggregation.

## Validation layers
Client validation gives immediate feedback, but the server is authoritative: finite numeric > 0 and <= 100 000 000, RUB, known price types, valid range ordering, catalog-checked operation/part, raw ID regex before truncation, ownership check before validation, and generic 422 errors so internal validation details are not leaked. Manual records are always marked `user_provided=true`, `verified=false`, and the exact warning is displayed wherever a manual price influences the result.

## Offline browser QA without paid AI
The demo mode uses only pre-saved local evidence matched by SHA256, so the UI flow could be exercised end-to-end with external AI disabled. Using a temporary HITL store keeps repository data clean. The QA run found the mixed-bounds display bug before commit; after the fix the same flow was re-run and verified.

## Interview phrasing
«I wired the pricing block to a dedicated ownership-checked pricing endpoint, kept manual prices separate from immutable AI evidence, made every add/edit/delete recalculate through the engine, and rendered bounds honestly so partial or user-provided estimates are never shown as complete or as 0 ₽.»
