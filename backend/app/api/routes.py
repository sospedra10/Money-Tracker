from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from typing import Any
from uuid import uuid5

from fastapi import APIRouter, HTTPException, Query

from app.api.schemas import (
    BalanceBatch,
    DashboardRequest,
    EntryCreate,
    EntryOut,
    EntryUpdate,
    HealthOut,
    LatestBalancesOut,
    MetaOut,
    ProjectionSettings,
)
from app.core.config import settings
from app.data.json_store import (
    BatchConflict,
    DEFAULT_CATEGORIES,
    INVESTMENT_CATEGORIES,
    NON_INVESTMENT_CATEGORIES,
    RISK_LIQUIDITY_PROFILE,
    VOLATILITY_ASSUMPTIONS,
    HistoryEntry,
    JsonStore,
)
from app.analytics.dashboard import build_dashboard_payload
from app.analytics.property import Home, HomeCreate, HomeUpdate, Portfolio, PropertyPlan


router = APIRouter()
store = JsonStore(settings.data_file, categories=DEFAULT_CATEGORIES, date_format="legacy")


def current_portfolio() -> Portfolio | None:
    today = date.today()
    plans = [
        PropertyPlan(Home.model_validate(item["versions"][-1]), today, len(item["versions"]), item["id"])
        for item in store.load_properties()
    ]
    return Portfolio(plans) if plans else None


@contextmanager
def property_errors() -> Iterator[None]:
    try:
        yield
    except BatchConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="No se encuentra el inmueble.") from exc


@router.post("/properties")
def add_property(payload: HomeCreate) -> dict:
    with property_errors():
        plan = PropertyPlan(payload.home, date.today(), 1)
        plan.id = store.add_property(payload.home.model_dump(mode="json"))
        return plan.report()


@router.put("/properties/{property_id}")
def save_property(property_id: str, payload: HomeUpdate) -> dict:
    with property_errors():
        plan = PropertyPlan(payload.home, date.today(), payload.revision + 1, property_id)
        store.update_property(property_id, payload.home.model_dump(mode="json"), payload.revision)
        return plan.report()


@router.delete("/properties/{property_id}", status_code=204, response_model=None)
def delete_property(property_id: str) -> None:
    with property_errors():
        store.set_property_deleted(property_id, True)


@router.post("/properties/{property_id}/restore", status_code=204, response_model=None)
def restore_property(property_id: str) -> None:
    with property_errors():
        store.set_property_deleted(property_id, False)


@router.get("/settings/projection")
def get_projection_settings() -> ProjectionSettings | None:
    saved = store.load_projection_settings()
    return ProjectionSettings.model_validate(saved) if saved else None


@router.put("/settings/projection")
def save_projection_settings(payload: ProjectionSettings) -> ProjectionSettings:
    store.save_projection_settings(payload.model_dump(mode="json"))
    return payload


@router.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    return HealthOut(details={"data_file": str(settings.data_file)})


@router.get("/meta", response_model=MetaOut)
def meta() -> MetaOut:
    return MetaOut(
        categories=DEFAULT_CATEGORIES,
        investment_categories=INVESTMENT_CATEGORIES,
        non_investment_categories=NON_INVESTMENT_CATEGORIES,
        risk_liquidity_profile=RISK_LIQUIDITY_PROFILE,
        volatility_assumptions=VOLATILITY_ASSUMPTIONS,
    )


@router.get("/history", response_model=list[EntryOut])
def history(
    category: str | None = None,
    limit: int = Query(default=5000, ge=1, le=100_000),
) -> list[EntryOut]:
    entries = store.load_history()
    if category is not None:
        entries = [e for e in entries if e.category == category]
    entries = sorted(entries, key=lambda e: e.date)
    return [
        EntryOut(id=e.id, date=e.date, category=e.category, amount=e.amount)
        for e in entries[-limit:]
    ]


@router.post("/history", response_model=EntryOut)
def add_history_entry(payload: EntryCreate) -> EntryOut:
    try:
        created = store.append_entry(
            HistoryEntry(
                id="",
                date=payload.date or datetime.now(),
                category=payload.category,
                amount=payload.amount,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return EntryOut(
        id=created.id,
        date=created.date,
        category=created.category,
        amount=created.amount,
    )


@router.post("/history/batch", response_model=list[EntryOut])
def add_balance_batch(payload: BalanceBatch) -> list[EntryOut]:
    entries = [
        HistoryEntry(
            id=f"{payload.request_id.hex}:{uuid5(payload.request_id, balance.category).hex}",
            date=payload.date,
            category=balance.category,
            amount=balance.amount,
        )
        for balance in payload.balances
    ]
    try:
        saved = store.append_balances(entries)
    except BatchConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return [EntryOut.model_validate(entry, from_attributes=True) for entry in saved]


@router.patch("/history/{entry_id}", response_model=EntryOut)
def update_history_entry(entry_id: str, payload: EntryUpdate) -> EntryOut:
    entry = HistoryEntry(
        id=entry_id,
        date=payload.date or datetime.now(),
        category=payload.category,
        amount=payload.amount,
    )
    try:
        updated = store.update_entry(entry)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="History entry not found") from exc
    return EntryOut(
        id=updated.id,
        date=updated.date,
        category=updated.category,
        amount=updated.amount,
    )


@router.delete("/history/{entry_id}", response_model=EntryOut)
def delete_history_entry(entry_id: str) -> EntryOut:
    try:
        deleted = store.delete_entry(entry_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="History entry not found") from exc
    return EntryOut(
        id=deleted.id,
        date=deleted.date,
        category=deleted.category,
        amount=deleted.amount,
    )


@router.get("/balances/latest", response_model=LatestBalancesOut)
def latest_balances() -> LatestBalancesOut:
    entries = store.load_history()
    portfolio = current_portfolio()
    if portfolio:
        entries.extend(portfolio.history)
    latest_by_cat: dict[str, HistoryEntry] = {}
    for entry in sorted(entries, key=lambda e: e.date):
        if entry.category not in DEFAULT_CATEGORIES:
            continue
        latest_by_cat[entry.category] = entry

    balances: dict[str, float] = {cat: 0.0 for cat in DEFAULT_CATEGORIES}
    as_of = datetime.fromtimestamp(0)
    for cat in DEFAULT_CATEGORIES:
        if cat not in latest_by_cat:
            continue
        balances[cat] = float(latest_by_cat[cat].amount)
        as_of = max(as_of, latest_by_cat[cat].date)

    total = float(sum(balances.values()))
    if as_of == datetime.fromtimestamp(0):
        as_of = datetime.now()

    return LatestBalancesOut(as_of=as_of, balances=balances, total=total)


@router.post("/analytics/dashboard")
def analytics_dashboard(payload: DashboardRequest) -> dict[str, Any]:
    entries = store.load_history()
    return build_dashboard_payload(
        entries,
        portfolio=current_portfolio(),
        contributions=payload.contributions,
        interest_rates=payload.interest_rates,
        months_to_analyze=payload.lookback_months or payload.months_to_analyze,
        projection_years=payload.projection_years,
        scenario_enabled=payload.scenario.enabled,
        scenario_savings_adjustment_pct=payload.scenario.savings_adjustment_pct,
        scenario_extra_monthly=payload.scenario.extra_monthly,
        scenario_interest_shift_pp=payload.scenario.interest_shift_pp,
        goal_amount=payload.goal.target_amount,
        goal_years=payload.goal.years,
        mc_simulations=payload.mc_simulations,
    )
