from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from app.analytics.property import Portfolio
from app.data.json_store import DEFAULT_CATEGORIES, HistoryEntry


def _as_dataframe(entries: list[HistoryEntry]) -> pd.DataFrame:
    if not entries:
        return pd.DataFrame(columns=["date", "category", "amount"])
    return pd.DataFrame(
        [{"date": e.date, "category": e.category, "amount": e.amount} for e in entries]
    )


def prepare_chart_data(
    entries: list[HistoryEntry],
    *,
    categories: list[str] = DEFAULT_CATEGORIES,
) -> pd.DataFrame:
    df = _as_dataframe(entries)
    if df.empty:
        return pd.DataFrame()

    df = df[df["category"].isin(categories)]
    if df.empty:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    aggregated = df.groupby(["date", "category"], as_index=False)["amount"].sum()
    pivoted = aggregated.pivot(index="date", columns="category", values="amount").sort_index()

    for category in categories:
        if category not in pivoted.columns:
            pivoted[category] = np.nan

    pivoted = pivoted[categories].ffill().fillna(0.0)
    pivoted.index = pd.to_datetime(pivoted.index)
    pivoted.index.name = "date"
    pivoted["Total"] = pivoted.sum(axis=1)
    return pivoted


def collapse_same_day(chart_data: pd.DataFrame) -> pd.DataFrame:
    if chart_data.empty:
        return pd.DataFrame()
    snapshots = chart_data.copy().reset_index()
    snapshots["date"] = pd.to_datetime(snapshots["date"]).dt.floor("D")
    snapshots = snapshots.groupby("date", as_index=False).last()
    snapshots["date"] = pd.to_datetime(snapshots["date"])
    return snapshots


def monthly_values(chart_data: pd.DataFrame) -> pd.DataFrame:
    if chart_data.empty:
        return pd.DataFrame()
    return chart_data.resample("ME").last().ffill().fillna(0.0)


def monthly_changes(monthly_df: pd.DataFrame) -> pd.DataFrame:
    if monthly_df.empty:
        return pd.DataFrame()
    return monthly_df.diff().fillna(0.0)


def monthly_changes_long(changes: pd.DataFrame) -> pd.DataFrame:
    if changes.empty:
        return pd.DataFrame(columns=["month", "category", "change"])
    out = changes.copy()
    out.index = out.index.to_period("M").to_timestamp()
    out = out.reset_index().rename(columns={"date": "month"})
    if "month" not in out.columns:
        out = out.rename(columns={out.columns[0]: "month"})
    melted = out.melt(id_vars="month", var_name="category", value_name="change")
    melted["month"] = pd.to_datetime(melted["month"]).dt.strftime("%Y-%m")
    return melted


def _default_interest_rates() -> dict[str, float]:
    return {
        "Bank": 0.0,
        "BBVA": 0.0,
        "Home Equity": 0.0,
        "Remuneration Account": 0.025,
        "ETFs and Stocks": 0.065,
        "Real Estate": 0.11,
        "Crypto": 0.01,
        "Reenlever": 0.11,
        "Staking": 0.03,
        "Others": 0.0,
    }


def normalize_interest_rates(rates: dict[str, float] | None) -> dict[str, float]:
    merged = _default_interest_rates()
    if rates:
        for key, value in rates.items():
            if key not in DEFAULT_CATEGORIES or key == "Home Equity":
                continue
            try:
                merged[key] = float(value)
            except (TypeError, ValueError):
                continue
    for category in DEFAULT_CATEGORIES:
        merged.setdefault(category, 0.0)
    return merged


def annual_passive_income(balances: dict[str, float], rates: dict[str, float]) -> float:
    return float(
        sum(float(balances.get(category, 0.0)) * float(rates.get(category, 0.0)) for category in DEFAULT_CATEGORIES)
    )


def infer_monthly_contributions(
    monthly_df: pd.DataFrame,
    *,
    interest_rates: dict[str, float],
) -> pd.DataFrame:
    if monthly_df.empty:
        return pd.DataFrame(columns=DEFAULT_CATEGORIES + ["Total"])

    categories = [category for category in DEFAULT_CATEGORIES if category in monthly_df.columns]
    previous = monthly_df[categories].shift(1)
    delta = monthly_df[categories].diff()
    expected_growth = pd.DataFrame(index=monthly_df.index, columns=categories, dtype=float)

    for category in categories:
        monthly_rate = float(interest_rates.get(category, 0.0)) / 12.0
        expected_growth[category] = previous[category].fillna(0.0) * monthly_rate

    inferred = (delta - expected_growth).iloc[1:].copy()
    if inferred.empty:
        return pd.DataFrame(columns=categories + ["Total"])
    # A home valuation is a snapshot, not a recurring monthly deposit.
    if "Home Equity" in inferred:
        inferred["Home Equity"] = 0.0
    inferred["Total"] = inferred.sum(axis=1)
    return inferred


def average_inferred_contributions(
    inferred_df: pd.DataFrame,
    *,
    lookback_months: int,
) -> dict[str, float]:
    categories = DEFAULT_CATEGORIES + ["Total"]
    if inferred_df.empty:
        return {category: 0.0 for category in categories}

    window = inferred_df.tail(lookback_months)
    return {
        category: float(window[category].mean()) if category in window.columns else 0.0
        for category in categories
    }


def deterministic_projection(
    *,
    balances: dict[str, float],
    interest_rates: dict[str, float],
    monthly_contributions: dict[str, float],
    years: int,
    as_of: datetime,
    portfolio: Portfolio | None = None,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, float]]:
    months = max(int(years) * 12, 0)
    current_values = {category: float(balances.get(category, 0.0)) for category in DEFAULT_CATEGORIES}
    # Average monthly outflow that could not be applied because the balance had run out.
    unapplied = {category: 0.0 for category in DEFAULT_CATEGORIES}

    rows = [
        {
            "date": pd.to_datetime(as_of).strftime("%Y-%m-%d"),
            "value": float(sum(current_values.values())),
        }
    ]

    if months == 0:
        return pd.DataFrame(rows), current_values, unapplied

    future_dates = pd.date_range(
        start=(pd.to_datetime(as_of) + pd.offsets.MonthBegin(1)).normalize(),
        periods=months,
        freq="MS",
    )

    if portfolio:
        future_dates = [pd.Timestamp(as_of) + pd.DateOffset(months=i) for i in range(1, months + 1)]

    for future_date in future_dates:
        for category in DEFAULT_CATEGORIES:
            if portfolio and category == "Home Equity":
                current_values[category] = portfolio.equity_at(future_date.date())
                continue
            monthly_rate = float(interest_rates.get(category, 0.0)) / 12.0
            contribution = float(monthly_contributions.get(category, 0.0))
            next_value = current_values[category] * (1 + monthly_rate) + contribution
            current_values[category] = max(next_value, 0.0)
            unapplied[category] += max(-next_value, 0.0) / months

        rows.append(
            {
                "date": future_date.strftime("%Y-%m-%d"),
                "value": float(sum(current_values.values())),
            }
        )

    return pd.DataFrame(rows), current_values, unapplied


def projection_summary(projection_df: pd.DataFrame, *, selected_years: int) -> list[dict[str, float | int | str]]:
    if projection_df.empty:
        return []

    horizon_years = sorted({year for year in (1, 3, 5, selected_years) if year <= selected_years})
    rows: list[dict[str, float | int | str]] = []

    for year in horizon_years:
        index = year * 12
        if index >= len(projection_df):
            continue
        rows.append(
            {
                "label": f"{year}y",
                "years": int(year),
                "total": float(projection_df.iloc[index]["value"]),
            }
        )

    return rows


def build_dashboard_payload(
    entries: list[HistoryEntry],
    *,
    interest_rates: dict[str, float] | None,
    months_to_analyze: int,
    projection_years: int,
    scenario_enabled: bool,
    scenario_savings_adjustment_pct: float,
    scenario_extra_monthly: float,
    scenario_interest_shift_pp: float,
    goal_amount: float,
    goal_years: int,
    mc_simulations: int,
    portfolio: Portfolio | None = None,
    contributions: dict[str, float] | None = None,
) -> dict[str, Any]:
    del (
        scenario_enabled,
        scenario_savings_adjustment_pct,
        scenario_extra_monthly,
        scenario_interest_shift_pp,
        goal_amount,
        goal_years,
        mc_simulations,
    )

    chart = prepare_chart_data(entries + portfolio.history if portfolio else entries)
    if chart.empty:
        return {
            "has_data": False,
            "properties": [],
            "message": "No hay datos todavía. Añade tu primer snapshot.",
        }

    snapshots = collapse_same_day(chart)
    latest_row = chart.iloc[-1]
    balances = {category: float(latest_row.get(category, 0.0)) for category in DEFAULT_CATEGORIES}
    total = float(latest_row.get("Total", 0.0))
    as_of = pd.to_datetime(chart.index.max()).to_pydatetime()
    rates = normalize_interest_rates(interest_rates)

    month_end = monthly_values(chart)
    month_changes = monthly_changes(month_end)
    changes_long = monthly_changes_long(month_changes)

    inferred_df = infer_monthly_contributions(month_end, interest_rates=rates)
    if portfolio and not inferred_df.empty:
        # Keep one-off purchase outflows and schedule-only months out of the savings estimate.
        observed = {entry.date.strftime("%Y-%m") for entry in entries}
        observed -= portfolio.signed_months
        inferred_df = inferred_df[inferred_df.index.strftime("%Y-%m").isin(observed)]
    inferred_avg = average_inferred_contributions(
        inferred_df,
        lookback_months=max(int(months_to_analyze), 1),
    )

    # Real Estate follows its own mortgage and growth settings.
    manual = {
        category: float(amount) for category, amount in (contributions or {}).items()
        if category in DEFAULT_CATEGORIES and category != "Home Equity"
    }
    used = {category: manual.get(category, inferred_avg.get(category, 0.0)) for category in DEFAULT_CATEGORIES}
    window = inferred_df.tail(max(int(months_to_analyze), 1))
    window_months = [] if window.empty else list(window.index.strftime("%Y-%m"))

    projection_df, projected_balances, unapplied = deterministic_projection(
        balances=balances,
        interest_rates=rates,
        monthly_contributions=used,
        years=projection_years,
        as_of=max(as_of, datetime.combine(portfolio.today, datetime.min.time())) if portfolio else as_of,
        portfolio=portfolio,
    )

    allocation = {
        category: (float(balance) / total) if total else 0.0
        for category, balance in balances.items()
    }
    liquidity_total = float(
        balances.get("Bank", 0.0)
        + balances.get("BBVA", 0.0)
        + balances.get("Remuneration Account", 0.0)
        + balances.get("Reenlever", 0.0)
    )

    return {
        "has_data": True,
        "properties": [plan.report() for plan in portfolio.plans] if portfolio else [],
        "latest": {
            "as_of": as_of.isoformat(),
            "balances": balances,
            "gross": round(total + (portfolio.debt if portfolio else 0), 2),
            "debt": portfolio.debt if portfolio else 0,
            "total": total,
        },
        "snapshots": {
            "series": snapshots.assign(
                date=lambda frame: pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
            ).to_dict(orient="records"),
        },
        "monthly": {
            "changes_long": changes_long.to_dict(orient="records"),
            "inferred_contributions": {
                "lookback_months": int(months_to_analyze),
                "total": float(inferred_avg.get("Total", 0.0)),
                "by_category": {
                    category: float(inferred_avg.get(category, 0.0))
                    for category in DEFAULT_CATEGORIES
                },
                "series": (
                    inferred_df.reset_index()
                    .assign(date=lambda frame: pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d"))
                    .to_dict(orient="records")
                    if not inferred_df.empty
                    else []
                ),
            },
        },
        "kpis": {
            "liquidity_total": liquidity_total,
            "annual_passive_income": annual_passive_income(balances, rates),
            "inferred_monthly_contribution_total": float(inferred_avg.get("Total", 0.0)),
        },
        "allocation": allocation,
        "projection": {
            "years": int(projection_years),
            "lookback_months": int(months_to_analyze),
            "deterministic": projection_df.to_dict(orient="records"),
            "summary": projection_summary(projection_df, selected_years=int(projection_years)),
            "warnings": {
                # Only automatic outflows: a manual one is the user's own choice.
                "unapplied_outflows": [
                    {"category": category, "monthly": round(amount, 2)}
                    for category, amount in unapplied.items()
                    if amount >= 50 and category not in manual
                ] if any(used[c] > 0 and c not in manual for c in DEFAULT_CATEGORIES) else [],
                "unseen_mortgage": portfolio.unseen_payments(window_months) if portfolio else 0,
            },
            "category_breakdown": [
                {
                    "category": category,
                    "current_balance": float(balances.get(category, 0.0)),
                    "annual_return": float(rates.get(category, 0.0)),
                    "inferred_monthly_contribution": float(inferred_avg.get(category, 0.0)),
                    "manual_contribution": manual.get(category),
                    "projected_balance": float(projected_balances.get(category, 0.0)),
                }
                for category in DEFAULT_CATEGORIES
            ],
        },
    }
