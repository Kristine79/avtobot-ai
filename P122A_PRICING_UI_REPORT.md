# P1.2.2.A Pricing UI & Manual Prices Report (factual)

## What was completed

### Pricing UI block (`client/src/components/hybrid-pricing-block.tsx`)
- Replaced the placeholder cost block in `hybrid-assessment-panel.tsx` with `HybridPricingBlock`.
- Block title: «Предварительная стоимость ремонта».
- Displays:
  - confirmed damaged parts (part, damage type, side, damage id);
  - informational `REPAIR` / `REPLACE` scenarios (no repair/replace selection controls);
  - cost breakdown: works (labor), parts, materials;
  - known subtotal (only known priced lines);
  - missing price positions (`Нет цены` / `Нет данных`, never `0 ₽`);
  - estimate completeness status (overall and per scenario) with honest partial/diagnostic/unavailable labels;
  - source details with dates and safe `http(s)` URLs;
  - exact warning for user-provided prices: `Цена указана пользователем. Независимая проверка не проводилась.`
- `FROM_PRICE` is rendered as `от X ₽`; missing bounds are never fabricated; ranges with equal low/high are shown as a single amount.
- Honest mixed bounds: fixed the engine so a component/subtotal bound is only reported when all priced lines have that bound. Mixing `FROM_PRICE` and `FIXED_PRICE` now yields a lower bound (`от X ₽`) instead of an inverted `20000 ₽ – 5000 ₽` range.
- Per-damage card placeholder text updated from «Стоимость ремонта пока не рассчитана» to point to the pricing block above.
- Loading, refreshing, disabled-by-flag, empty and error states are handled; manual form has client-side validation and server error messages.

### Manual prices UI
- Buttons: «Добавить цену детали», «Добавить цену работы».
- Line selector uses actual pricing scenario lines grouped by cost kind (part/labor/material); diagnostic-required labor lines are excluded from labor selection.
- Supported price types: `FIXED_PRICE`, `FROM_PRICE`, `RANGE_PRICE` (with upper bound); optional comment; date preserved on edit.
- Edit form is prefilled from the saved record and sends the same `manual_price_id`; delete removes the record.
- After each POST/DELETE the UI re-fetches `GET .../pricing`, shows a success message and the recalculated breakdown.
- The manual-price warning is shown in the manual panel, on user-priced scenario lines, and in source details.

### Backend changes
- `python-backend/repair_cost_engine.py`:
  - per-scenario `cost_breakdown` (`labor` / `parts` / `materials` with low/base/high, priced/unpriced counts, `has_data`);
  - enriched `missing_items` (`vehicle_part`, `operation_name`, `cost_kind`), `confirmed_damages`, `source_details`, `manual_prices_used`;
  - deterministic sorted `sources`;
  - line metadata: `vehicle_part`, `operation_name`, `operation_kind`, `cost_kind`, manual source fields (`manual_price_id`, `user_provided`, `verified`, `comment`);
  - honest bound gating for mixed FROM/FIXED/RANGE lines;
  - overall `estimate_status` derived from scenario statuses.
- `python-backend/hitl_store.py`:
  - strict manual price validation: finite positive numeric price `<= 100 000 000`, RUB only, known price types, RANGE requires `price_max >= price`, FROM has no invented max, FIXED max equals price;
  - raw `manual_price_id` validated before truncation; operation checked against `OPERATION_CATALOG`; canonical part checked against `CANONICAL_PARTS`; category defaults from operation;
  - ownership verified before payload validation; upsert replaces a matching ID in place without duplicates;
  - `verified=false`, `user_provided=true`; only `entry.manual_prices` changes, `ai_result` stays immutable.
- `python-backend/app.py`: CORS `allow_methods` includes `DELETE` for the manual-price delete route.

### Frontend ↔ Pricing API interaction
1. Frontend calls `GET /api/hybrid/assessment/{id}/pricing` with `X-Assessment-Token`.
2. Express proxy (`server/hybridProxy.ts`) forwards to Python `GET /v3/assessment/{id}/pricing`, adding the server-side `X-API-Key` and forwarding the browser token; errors are sanitized.
3. Python validates flags/auth/ownership; returns `{assessment_id, enabled, repair_cost, note}` when pricing is disabled, or `{assessment_id, enabled: true, manual_prices, estimate}` when enabled.
4. Manual add/edit calls `POST /api/hybrid/assessment/{id}/manual-price` with token and payload (`manual_price_id` on edit); Python upserts into the assessment's `manual_prices` list and returns the saved record.
5. Delete calls `DELETE /api/hybrid/assessment/{id}/manual-price/{manual_price_id}` with token.
6. The UI never edits the AI snapshot or `final`; it refetches `GET .../pricing` after each mutation, and the engine recalculates the estimate with `manual_prices` first (user-provided prices override matching lines) while returning the updated breakdown and warning metadata.

## Changed files
- `client/src/components/hybrid-pricing-block.tsx` (new)
- `client/src/components/hybrid-assessment-panel.tsx`
- `python-backend/repair_cost_engine.py`
- `python-backend/hitl_store.py`
- `python-backend/app.py`
- `python-backend/test_p122_pricing_ui.py` (new)

## Checks

### Python tests
- Targeted: `pytest test_p122_pricing_ui.py test_p12_repair_cost_engine.py test_p11_pricing.py -q` → **58 passed**.
- Full: `pytest -q` → **267 passed** (baseline before P1.2.2.A was 239; +28 new tests).

New tests cover:
- pricing disabled by default / hybrid flag required;
- API key and ownership checks, foreign token on GET/POST/DELETE cannot read or mutate (403);
- manual part price add → recalc → edit (same ID, no duplicate) → delete → recalc;
- `ai_result` immutability across add/edit/delete;
- manual labor price FIXED / FROM_PRICE / RANGE_PRICE behavior (no guessed midpoint, no invented base/high);
- missing part price stays `null` (never `0`) and marks estimate incomplete;
- invalid prices rejected without mutation (0, negative, non-numeric, `nan`, `inf`, over limit, boolean, bad range, bad currency/category/operation/part/ID);
- validation error does not leak details (422 `invalid_manual_price`);
- repeated delete returns controlled 422 `manual_price_not_found`;
- engine breakdown, source metadata, mixed FROM/FIXED bound gating.

### TypeScript / build
- `npm run check` (`tsc`): **exit 1** due only to pre-existing errors in `server/replit_integrations/*` (`audio/routes.ts`, `batch/utils.ts`, `chat/routes.ts`, `chat/storage.ts`, `image/client.ts`, `image/routes.ts`). No errors in changed/new client files. Pre-existing errors were not hidden or modified.
- `npm run build`: **passed** (client Vite build + server esbuild build).

### Local browser QA (manual, no paid AI)
Environment: local Python FastAPI (`127.0.0.1:8000`) + Express/Vite dev server (`localhost:3000`), locally enabled flags `AVTOBOT_HYBRID_ENABLED=1`, `AVTOBOT_PRICING_ENGINE_ENABLED=1`, `AVTOBOT_HYBRID_MODES=demo`, `AVTOBOT_EXTERNAL_AI_ENABLED=0`; temp HITL store outside repo. Demo image `python-backend/eval_results_independent/images/ind_FB_1.jpg` matched local SHA256 offline cache; no external AI calls were made.

Observed results:
- Initial block rendered damaged parts, REPAIR/REPLACE scenarios, breakdown, missing items (`Нет цены`), statuses (`DIAGNOSTIC_REQUIRED` overall, `PARTIAL_ESTIMATE` / `DIAGNOSTIC_REQUIRED` scenarios), sources/dates.
- Add manual part price 25 000 ₽ (`replace_part`, FIXED): success message «Цена сохранена. Расчёт обновлён.»; parts `25 000 ₽`; known subtotal `25 000 ₽`; line shows «Цена пользователя» and the exact warning; warning also in manual panel and source details; source/date `user_provided · Дата: 2026-12-27`.
- Edit same price to 30 000 ₽: form prefilled `25000`; after save one record remains with the same `manual_price_id`; parts and subtotal become `30 000 ₽`.
- Delete price: message «Цена удалена. Расчёт обновлён.»; list empty; parts `Нет цены`; subtotal `Нет данных`; line back to `Нет цены`; manual warning removed.
- Client-side validation: empty and negative amounts show «Укажите цену больше 0 и не более 100 000 000 ₽.» without request.
- Add manual labor price 5 000 ₽ (`surface_repair`, FIXED) with reference FROM prices present: before fix UI showed inverted `20 000 ₽ – 5 000 ₽`; after engine gate fix, UI shows «Работы от 20 000 ₽», subtotal «от 21 000 ₽» (no inverted range); deleting restores «Работы от 18 500 ₽».
- Browser console errors: 0 during checked flow. After QA, local servers were stopped and the temp HITL directory removed.

## Blockers / not done
- Confirmed real part price sources remain unavailable (0 confirmed part prices); `ECONOMY` / `STANDARD` / `OEM` stay unavailable without fake differences.
- Restricted reference observations from earlier stages still exist in old Git commits (`580a90a`, `63f530f`); current tracked loader keeps them in gitignored `.local/pricing_reference_observations.json`; no history rewrite performed.
- `npm run check` remains nonzero because of pre-existing `server/replit_integrations/*` TypeScript errors.
- No reactive recalculation after HITL actions and no repair/replace selection UI (out of scope for P1.2.2.A).
- Manual material prices are supported by API/engine but UI exposes only part and labor add buttons as required.
- No deploy, no production default changes, no paid/external AI calls, no new dependencies.

## Safety / secret scan
- Changed/new files scanned for secrets/tokens/keys and local personal data; none committed.
- `.local` reference observations and local HITL data were not added or modified; QA used a temp directory outside the repo.
- `git diff --check` clean before commit.
