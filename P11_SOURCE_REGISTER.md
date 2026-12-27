# P1.1 Source Register (Russian Pricing / Market Data)

Checked at: 2026-05-13 (documentation/status review only; no scraping, no paid access).

| Source | URL | Purpose | Official API | Formats | Auth | Free access | Limits | Automation constraints | Attribution | License / rights | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| РСА | https://autoins.ru/ | Baseline справочники запчастей/нормочасов/материалов (ОСАГО контекст) | Public programmatic API not confirmed | Web/reference tables (varies) | Not confirmed | Public reference materials may exist; programmatic access not confirmed | Not confirmed | No scraper; use only officially permitted access/manual verified extracts | Attribute RSA when used | Terms/rights require verification before production | reference_only |
| ROSSKO | https://api.rossko.ru/ | Parts catalog: articles, prices, analogs, availability, delivery | Yes (API 2.1 docs published) | HTTP API (JSON/XML per docs) | API key/account required | Not confirmed as free public | Contract/account dependent | Official API only, no scraping | Per contract/docs | Data rights per ROSSKO terms | not_configured |
| ZZap | https://wiki.zzap.ru/category/api-new/ | New/used parts offers, regional prices, stats | Yes (wiki docs) | JSON (per wiki) | API key required | Not confirmed | Limits/mass monitoring restricted (verify) | Respect limits; no crawler | Per API terms | Rights depend on ZZap/source offers | not_configured |
| Автопитер | https://autopiter.ru/news/877 | Parts/supplier offers | Web-service announced; access details need verification | Web-service (verify) | Access required (not confirmed) | Not confirmed | Not confirmed | Official web-service only, no scraping | Per terms | Terms require verification | not_configured |
| auto.ru (Yandex Verticals) | https://yandex.ru/dev/autoru/doc/ru/ | Future market value (`stats/predict`, `stats/partner/predict_by_vin_or_lp`) | Documentation published | JSON (per docs) | Partner authorization required | Not confirmed | Not confirmed | Official API only with permitted access | Per API/partner terms | Commercial rights per Yandex/auto.ru | not_configured |
| Drom | https://www.drom.ru/commerce/dromsearch/ | Future market/reference comparables search | Public search UI; API/access not confirmed | Web/HTML | Not confirmed | Public viewing may exist; automation not confirmed | Not confirmed | No crawler/scraper; follow ToS/robots | Attribute source | Data rights belong to Drom/rightsholders | not_configured |

## Notes (confirmed vs assumptions)

**Confirmed facts (limited):**
- Official documentation/pages exist for ROSSKO API, ZZap API wiki, auto.ru API docs, Avtopiter web-service announcement, Drom search page, RSA site.
- No public free programmatic access was confirmed for these providers in this run.

**Assumptions (not proof):**
- Providers may be usable after legal access/contract/key approval.
- RSA reference tables may be useful as baseline but not as live market feed.

**Policy:**
- Documentation availability != free access.
- Mirror license != original dataset rights.
- No fake “working” API integrations; unconfigured providers return `not_configured`.
