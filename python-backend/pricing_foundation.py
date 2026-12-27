"""P1.1 pricing foundation: source register, vehicle identity, parts catalog,
provider interfaces, reference/offline pricing data, repair operations,
double-counting guardrails, freshness/fallback, and market-value contract.

This module is intentionally offline-safe:
- no paid APIs
- no scraping/crawling
- no LLM price invention
- no final repair cost calculation
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, Protocol

# ---------------------------------------------------------------------------
# Freshness / status
# ---------------------------------------------------------------------------

FreshnessStatus = Literal["fresh", "stale", "unavailable", "reference_only", "demo_only"]
ProviderStatus = Literal["ready", "configured", "not_configured", "reference_only", "blocked"]
PriceKind = Literal["part", "labor", "material", "market_value"]

PartCondition = Literal["OEM_NEW", "AFTERMARKET_NEW", "USED_OEM", "USED_OTHER", "UNKNOWN"]
ApplicabilityStatus = Literal["confirmed", "likely", "unknown", "mismatch"]
AvailabilityStatus = Literal["in_stock", "order", "unknown", "unavailable"]

SCENARIOS = ("ECONOMY", "STANDARD", "OEM")


def freshness_from_observed(observed_at: str | None, *, today: date | None = None, stale_after_days: int = 90) -> FreshnessStatus:
    if not observed_at:
        return "unavailable"
    try:
        obs = date.fromisoformat(observed_at)
    except ValueError:
        return "unavailable"
    today = today or date.today()
    age = (today - obs).days
    if age < 0:
        return "unavailable"
    return "fresh" if age <= stale_after_days else "stale"


# ---------------------------------------------------------------------------
# Source register
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    name: str
    url: str
    purpose: str
    official_api: str  # yes/no/partial + note
    data_formats: list[str]
    auth_required: str
    free_access: str
    rate_limits: str
    automation_constraints: str
    attribution_required: str
    license_notes: str
    commercial_rights: str
    checked_at: str
    integration_status: ProviderStatus
    confirmed_facts: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "name": self.name,
            "url": self.url,
            "purpose": self.purpose,
            "official_api": self.official_api,
            "data_formats": self.data_formats,
            "auth_required": self.auth_required,
            "free_access": self.free_access,
            "rate_limits": self.rate_limits,
            "automation_constraints": self.automation_constraints,
            "attribution_required": self.attribution_required,
            "license_notes": self.license_notes,
            "commercial_rights": self.commercial_rights,
            "checked_at": self.checked_at,
            "integration_status": self.integration_status,
            "confirmed_facts": list(self.confirmed_facts),
            "assumptions": list(self.assumptions),
        }


SOURCE_REGISTER: tuple[SourceRecord, ...] = (
    SourceRecord(
        source_id="rsa",
        name="РСА (Российский союз автостраховщиков)",
        url="https://autoins.ru/",
        purpose="Справочный baseline: средние стоимости запчастей, нормочасов и материалов по регионам РФ для ОСАГО.",
        official_api="Не подтверждён публичный программный API для общего использования.",
        data_formats=["web/html", "published reference tables (format varies)"],
        auth_required="unknown / not confirmed for public API",
        free_access="Публичные справочные материалы могут быть доступны на сайте; программный доступ не подтверждён.",
        rate_limits="not confirmed",
        automation_constraints="Не создавать scraper; использовать только официально разрешённый доступ/вручную подтверждённые выдержки.",
        attribution_required="Указывать источник РСА при использовании справочных данных.",
        license_notes="Права/условия использования справочников требуют отдельной проверки перед production use.",
        commercial_rights="not confirmed",
        checked_at="2026-05-13",
        integration_status="reference_only",
        confirmed_facts=[
            "РСА публикует справочную информацию, используемую в контексте ОСАГО.",
        ],
        assumptions=[
            "Справочники РСА могут быть полезны как baseline, но не как live market feed.",
        ],
    ),
    SourceRecord(
        source_id="rossko",
        name="ROSSKO API",
        url="https://api.rossko.ru/",
        purpose="Каталог запчастей: артикулы, цены, аналоги, наличие, сроки доставки.",
        official_api="Да, официальная документация API 2.1 опубликована.",
        data_formats=["JSON/XML (per API docs)", "HTTP API"],
        auth_required="Требуется ключ/учётные данные (уточнить по договору/кабинету).",
        free_access="Не подтверждено как полностью бесплатный публичный доступ; требуется проверка условий.",
        rate_limits="not confirmed; depends on contract/account",
        automation_constraints="Использовать только официальный API по условиям доступа; не скрейпить сайт.",
        attribution_required="Уточнить в договоре/документации API.",
        license_notes="Права на данные API определяются условиями ROSSKO.",
        commercial_rights="not confirmed",
        checked_at="2026-05-13",
        integration_status="not_configured",
        confirmed_facts=[
            "Существует официальная страница документации ROSSKO API 2.1.",
        ],
        assumptions=[
            "API пригоден как будущий PartPriceProvider после получения доступа.",
        ],
    ),
    SourceRecord(
        source_id="zzap",
        name="ZZap API",
        url="https://wiki.zzap.ru/category/api-new/",
        purpose="Агрегатор предложений запчастей: новые/б/у, региональные предложения, статистика цен.",
        official_api="Да, документирован API (wiki).",
        data_formats=["JSON (per API wiki)"],
        auth_required="Требуется API key.",
        free_access="Не подтверждено; ключ и условия доступа требуют проверки.",
        rate_limits="Ограничения/массовый мониторинг ограничены (требует проверки конкретных лимитов).",
        automation_constraints="Не создавать crawler; соблюдать лимиты и правила API.",
        attribution_required="Уточнить в условиях API.",
        license_notes="Права на выдаваемые данные зависят от ZZap и источников предложений.",
        commercial_rights="not confirmed",
        checked_at="2026-05-13",
        integration_status="not_configured",
        confirmed_facts=[
            "Существует документация ZZap API.",
        ],
        assumptions=[
            "Может использоваться как reference/market feed после легального доступа.",
        ],
    ),
    SourceRecord(
        source_id="autopiter",
        name="Автопитер Web Service",
        url="https://autopiter.ru/news/877",
        purpose="Запчасти и предложения поставщиков (в т.ч. OEM/aftermarket/used в выдаче).",
        official_api="Объявлен web-service; детали доступа требуют проверки.",
        data_formats=["web-service (format to verify)"],
        auth_required="Требуется доступ/учётные данные (не подтверждено публично).",
        free_access="Не подтверждено.",
        rate_limits="not confirmed",
        automation_constraints="Не скрейпить; только официальный web-service при наличии доступа.",
        attribution_required="Уточнить в условиях.",
        license_notes="Условия использования web-service/данных требуют проверки.",
        commercial_rights="not confirmed",
        checked_at="2026-05-13",
        integration_status="not_configured",
        confirmed_facts=[
            "Публичная страница Автопитера упоминает web-service.",
        ],
        assumptions=[
            "Может стать поставщиком цен/наличия после подтверждения доступа.",
        ],
    ),
    SourceRecord(
        source_id="autoru",
        name="auto.ru / Яндекс Вертикали API",
        url="https://yandex.ru/dev/autoru/doc/ru/",
        purpose="Будущая рыночная оценка автомобиля (предикт по параметрам/VIN/госномеру).",
        official_api="Документация API опубликована.",
        data_formats=["JSON (per docs)"],
        auth_required="Требуется авторизация/доступ партнёра.",
        free_access="Не подтверждено как бесплатный общий доступ.",
        rate_limits="not confirmed",
        automation_constraints="Не скрейпить; использовать официальный API только с разрешённым доступом.",
        attribution_required="Согласно условиям API/партнёрства.",
        license_notes="Коммерческие права и условия определяются Яндекс/auto.ru.",
        commercial_rights="not confirmed",
        checked_at="2026-05-13",
        integration_status="not_configured",
        confirmed_facts=[
            "Документация содержит endpoints stats/predict и stats/partner/predict_by_vin_or_lp (по предоставленному исследованию/документации).",
        ],
        assumptions=[
            "Подходит для MarketValueProvider после получения доступа.",
        ],
    ),
    SourceRecord(
        source_id="drom",
        name="Drom commerce search",
        url="https://www.drom.ru/commerce/dromsearch/",
        purpose="Будущий market/reference provider по объявлениям/поиску.",
        official_api="Публичный интерфейс поиска; API/условия доступа требуют отдельной проверки.",
        data_formats=["web/html"],
        auth_required="not confirmed",
        free_access="Публичный просмотр может быть доступен; автоматизация не подтверждена.",
        rate_limits="not confirmed",
        automation_constraints="Не создавать crawler/scraper; соблюдать ToS/robots/ограничения.",
        attribution_required="Указывать источник при ручных/разрешённых ссылках.",
        license_notes="Права на данные объявлений принадлежат Drom/правообладателям.",
        commercial_rights="not confirmed",
        checked_at="2026-05-13",
        integration_status="not_configured",
        confirmed_facts=[
            "Публичная страница поиска Drom доступна как web-интерфейс.",
        ],
        assumptions=[
            "Можно рассматривать только как будущий provider при подтверждённом легальном доступе.",
        ],
    ),
)


def get_source_register() -> list[dict[str, Any]]:
    return [s.to_dict() for s in SOURCE_REGISTER]


def get_source(source_id: str) -> dict[str, Any] | None:
    sid = (source_id or "").strip().lower()
    for src in SOURCE_REGISTER:
        if src.source_id == sid:
            return src.to_dict()
    return None
