# P1.1.1 Reference Data Register

## Scope
Small real public reference price observations for local research/demo pricing foundation. Not final repair cost, not live offers.

## Sources (real observations)

| Source | URL | Region | Observed at | Verification | Legal/usage note |
|---|---|---|---|---|---|
| JapAuto | https://japauto.ru/price/prejskurant-na-kuzovnoj-remont (+ /price) | Москва | 2026-05-13 | URL fetched in this run; values based on user-provided external web research (ChatGPT 27.12.2026) context; marked partially verified | Public pricelist observation; informational; rights unconfirmed; local demo only |
| 54КузовНСК | https://54kuzovnsk.ru/tseny/ | Новосибирск | 2026-05-13 | Web-fetched in this run; table values observed | Site states informational, not public offer; terms page exists; rights unconfirmed; local demo only |
| Авторама | https://autorama-kaluga.ru/services/auto-body-shops/ | Калуга | 2026-05-13 | Web-fetched in this run; values observed | Public price observation; rights unconfirmed; local demo only |
| Цех 40 | https://tseh40.ru/malyarnye-raboty/ | Калуга | 2026-05-13 | Web-fetched in this run; values observed | Site states informational/clarify actual cost; update date not confirmed; local demo only |

## Record counts
- Real reference observation records: **44**
- Synthetic fixtures (separate): **6**
- Regions covered: **Москва, Калуга, Новосибирск**
- Operations covered (examples): body_work_hour, fitting_work_hour, dent_repair_hour, paint_element, local_painting, paint_element_bundled, dent_repair, body_repair, materials, color_matching, polish, bench_setup, body_alignment, paint_element_new_part
- Parts covered: front_bumper, hood, roof, sill, front_door, fender, quarter_panel, trunk_or_tailgate, body_shell, unknown (generic)

## Price semantics used
- `FROM_PRICE` ("от ...") — lower bound only; no upper bound invented.
- `FIXED_PRICE` — explicit single price.
- `RANGE_PRICE` — explicit min/max range.
- `HOURLY_FROM_PRICE` — hourly lower bound.

## Provenance fields stored per record
`source/source_name`, `source_url`, `observed_at`, `published_at`, `last_updated_at` (if known), `verification_method`, `verification_status`, `legal_status`, `price_type`, `materials_included`, `operation_scope`, `vehicle_applicability`, `notes`.

## Safety rules
- No scraping/captcha bypass.
- Not a confirmed commercial offer.
- No fabricated upper bounds / averages / final totals.
- Bundled prices not mixed with separate material/work lines.
- Materials inclusion may be `unknown`.
- Synthetic records are isolated (`synthetic_fixture`/`demo_only`).
