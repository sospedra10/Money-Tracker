"""Real estate portfolio. Scheduled figures never post to a cash account."""
from __future__ import annotations

from calendar import monthrange
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.data.json_store import HistoryEntry

Money = Annotated[float, Field(ge=0, le=1e10, allow_inf_nan=False, multiple_of=0.01)]


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    kind: Literal["valuation", "extra", "balance"]
    amount: Money


class Home(BaseModel):
    """A property. A principal of zero means it has no mortgage."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(default="Mi vivienda", min_length=1, max_length=60)
    bank: str = Field(default="", max_length=40)
    ownership: float = Field(default=100, gt=0, le=100)
    signed: date
    purchase: Money
    appraisal: Money
    principal: Money = 0
    rate: float = Field(default=0, ge=0, le=100)
    months: int = Field(default=1, ge=1, le=600)
    payment: Money = 0
    adjustment: Money = 0
    postage: Money = 0
    fein_total: Money = 0
    itp: Money = 0
    closing: Money = 0
    renovations: Money = 0
    ibi: Money = 0
    community: Money = 0
    insurance: Money = 0
    maintenance: Money = 0
    rent: Money = 0
    growth: float = Field(default=0, ge=-20, le=20)
    changes: list[Change] = Field(default_factory=list, max_length=3000)


class HomeCreate(BaseModel):
    home: Home


class HomeUpdate(HomeCreate):
    revision: int = Field(ge=1)


def cents(value: float) -> int:
    return round(value * 100)


def month_end(start: date, offset: int) -> date:
    year, m = divmod(start.year * 12 + start.month - 1 + offset, 12)
    return date(year, m + 1, monthrange(year, m + 1)[1])


class PropertyPlan:
    def __init__(self, home: Home, today: date, revision: int, id: str = ""):
        self.id = id
        self.home = home
        self.share = home.ownership / 100
        self.today = today
        self.revision = revision
        if not date(1900, 1, 1) <= home.signed <= today:
            raise ValueError("Revisa la fecha de firma.")
        if not min(home.purchase, home.appraisal):
            raise ValueError("El precio y la tasación deben ser positivos.")
        if home.principal and not home.payment:
            raise ValueError("Introduce la cuota de la hipoteca.")
        events = {}
        for change in home.changes:
            if not home.signed <= change.date <= today:
                raise ValueError("La fecha debe estar entre la firma y hoy.")
            day = events.setdefault(change.date, {})
            if change.kind in day:
                raise ValueError("Ya existe ese registro en esa fecha. Edita el importe existente.")
            if change.kind != "valuation" and not home.principal:
                raise ValueError("Este inmueble no tiene hipoteca. Elimina sus registros de deuda o añade la hipoteca.")
            if change.kind != "balance" and not change.amount:
                raise ValueError("Introduce un importe mayor que cero.")
            day[change.kind] = cents(change.amount)

        # Month 0 only exists when the bank charges a partial first month of interest.
        first = 0 if home.adjustment else 1
        dues = {month_end(home.signed, i): i for i in range(first, home.months + 1)} if home.principal else {}
        # Without a payment calendar, yearly points still draw the expected value.
        yearly = set() if home.principal else {month_end(today, 12 * i) for i in range(1, 16)}
        debt, value = cents(home.principal), cents(home.appraisal)
        rate = Decimal(str(home.rate)) / 1200
        self.rows = []
        self.history = []
        self.points = []
        self.confirmed = None
        self.debt, self.value = home.principal, home.appraisal
        self.valued = max((c.date for c in home.changes if c.kind == "valuation"), default=home.signed)
        for day in sorted({home.signed, *dues, *events, *yearly}):
            event = events.get(day, {})
            value = event.get("valuation", value)
            due = dues.get(day)
            if home.principal and day > today and not debt:
                break
            if due is not None and debt:
                interest = cents(home.adjustment) if due == 0 else int(
                    (debt * rate).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
                )
                principal = 0 if due == 0 else min(debt, cents(home.payment) - interest)
                if due == home.months:
                    principal = debt
                if due and principal <= 0:
                    raise ValueError("La cuota debe cubrir los intereses y amortizar capital.")
                debt -= principal
                self.rows.append(dict(date=day, principal=principal / 100, interest=interest / 100,
                                      total=(principal + interest + cents(home.postage)) / 100,
                                      debt=debt / 100))
            if event.get("extra", 0) > debt:
                raise ValueError("La amortización supera la deuda pendiente en esa fecha.")
            debt -= event.get("extra", 0)
            if "balance" in event:
                debt = event["balance"]
                if day >= month_end(home.signed, home.months) and debt:
                    raise ValueError("Hay saldo pendiente después del vencimiento. Revisa el plazo.")
                self.confirmed = day
            if self.rows and self.rows[-1]["date"] == day:
                self.rows[-1]["debt"] = debt / 100
            if day <= today:
                self.debt, self.value = debt / 100, value / 100
                self.history.append(HistoryEntry("home-" + day.isoformat(), datetime.combine(day, datetime.min.time()),
                                                 "Home Equity", self.owned((value - debt) / 100)))
            self.points.append(dict(date=day, debt=debt / 100, value=self.project_value(day, value / 100)))

    def owned(self, amount: float) -> float:
        return round(amount * self.share, 2)

    def project_value(self, day: date, value: float) -> float:
        years = max((day - self.today).days, 0) / 365.2425
        return round(value * (1 + self.home.growth / 100) ** years, 2)

    def equity_at(self, day: date) -> float:
        debt = next(p["debt"] for p in reversed(self.points) if p["date"] <= day)
        return self.owned(self.project_value(day, self.value) - debt)

    @property
    def estimate(self) -> float:
        """What the last valuation would be worth today at the expected yearly growth."""
        years = (self.today - self.valued).days / 365.2425
        return round(self.value * (1 + self.home.growth / 100) ** years, 2)

    def report(self) -> dict:
        return dict(id=self.id, valued=self.valued, estimate=self.estimate, home=self.home, revision=self.revision, today=self.today, confirmed=self.confirmed,
                    value=self.value, debt=self.debt, payments=self.rows, points=self.points)


class Portfolio:
    """Every active property, added up by the share the user owns."""

    def __init__(self, plans: list[PropertyPlan]):
        self.plans = plans
        self.today = max(plan.today for plan in plans)
        self.debt = round(sum(plan.owned(plan.debt) for plan in plans), 2)
        self.signed_months = {plan.home.signed.strftime("%Y-%m") for plan in plans}
        by_day: dict[datetime, dict[int, float]] = {}
        for index, plan in enumerate(plans):
            for entry in plan.history:
                by_day.setdefault(entry.date, {})[index] = entry.amount
        self.history = []
        current: dict[int, float] = {}
        for day in sorted(by_day):
            current.update(by_day[day])
            self.history.append(HistoryEntry("home-" + day.date().isoformat(), day, "Home Equity",
                                             round(sum(current.values()), 2)))

    def equity_at(self, day: date) -> float:
        return round(sum(plan.equity_at(day) for plan in self.plans), 2)

    def unseen_payments(self, months: list[str]) -> float:
        """Monthly instalments that none of these observed months could already include."""
        return round(sum(
            plan.owned(plan.home.payment + plan.home.postage) for plan in self.plans
            if plan.debt and not any(month > plan.home.signed.strftime("%Y-%m") for month in months)
        ), 2)
