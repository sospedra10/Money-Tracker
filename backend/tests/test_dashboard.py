from __future__ import annotations

import unittest
from datetime import datetime

from app.analytics.dashboard import build_dashboard_payload
from app.data.json_store import HistoryEntry


class DashboardAnalyticsTests(unittest.TestCase):
    def test_same_day_updates_collapse_to_last_snapshot(self) -> None:
        payload = build_dashboard_payload(
            [
                HistoryEntry(
                    id="1",
                    date=datetime(2026, 1, 31, 10, 0, 0),
                    category="Bank",
                    amount=100.0,
                ),
                HistoryEntry(
                    id="2",
                    date=datetime(2026, 1, 31, 20, 0, 0),
                    category="Bank",
                    amount=150.0,
                ),
            ],
            interest_rates={"Bank": 0.0},
            months_to_analyze=6,
            projection_years=1,
            scenario_enabled=False,
            scenario_savings_adjustment_pct=0.0,
            scenario_extra_monthly=0.0,
            scenario_interest_shift_pp=0.0,
            goal_amount=0.0,
            goal_years=1,
            mc_simulations=0,
        )

        self.assertTrue(payload["has_data"])
        self.assertEqual(len(payload["snapshots"]["series"]), 1)
        self.assertEqual(payload["snapshots"]["series"][0]["Bank"], 150.0)

    def test_inferred_monthly_contribution_uses_delta_minus_growth(self) -> None:
        payload = build_dashboard_payload(
            [
                HistoryEntry(
                    id="1",
                    date=datetime(2026, 1, 31, 12, 0, 0),
                    category="Bank",
                    amount=1000.0,
                ),
                HistoryEntry(
                    id="2",
                    date=datetime(2026, 2, 28, 12, 0, 0),
                    category="Bank",
                    amount=1100.0,
                ),
            ],
            interest_rates={"Bank": 0.12},
            months_to_analyze=1,
            projection_years=1,
            scenario_enabled=False,
            scenario_savings_adjustment_pct=0.0,
            scenario_extra_monthly=0.0,
            scenario_interest_shift_pp=0.0,
            goal_amount=0.0,
            goal_years=1,
            mc_simulations=0,
        )

        inferred = payload["monthly"]["inferred_contributions"]
        self.assertAlmostEqual(inferred["by_category"]["Bank"], 90.0, places=6)
        self.assertAlmostEqual(inferred["total"], 90.0, places=6)

    def test_projection_changes_with_lookback_window(self) -> None:
        entries = [
            HistoryEntry(
                id="1",
                date=datetime(2026, 1, 31, 12, 0, 0),
                category="Bank",
                amount=1000.0,
            ),
            HistoryEntry(
                id="2",
                date=datetime(2026, 2, 28, 12, 0, 0),
                category="Bank",
                amount=1200.0,
            ),
            HistoryEntry(
                id="3",
                date=datetime(2026, 3, 31, 12, 0, 0),
                category="Bank",
                amount=1210.0,
            ),
        ]

        short_window = build_dashboard_payload(
            entries,
            interest_rates={"Bank": 0.0},
            months_to_analyze=1,
            projection_years=1,
            scenario_enabled=False,
            scenario_savings_adjustment_pct=0.0,
            scenario_extra_monthly=0.0,
            scenario_interest_shift_pp=0.0,
            goal_amount=0.0,
            goal_years=1,
            mc_simulations=0,
        )
        long_window = build_dashboard_payload(
            entries,
            interest_rates={"Bank": 0.0},
            months_to_analyze=2,
            projection_years=1,
            scenario_enabled=False,
            scenario_savings_adjustment_pct=0.0,
            scenario_extra_monthly=0.0,
            scenario_interest_shift_pp=0.0,
            goal_amount=0.0,
            goal_years=1,
            mc_simulations=0,
        )

        self.assertNotEqual(
            short_window["projection"]["summary"][0]["total"],
            long_window["projection"]["summary"][0]["total"],
        )


if __name__ == "__main__":
    unittest.main()
