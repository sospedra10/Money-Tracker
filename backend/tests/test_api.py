from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from app.api import routes
from app.data.json_store import DEFAULT_CATEGORIES, JsonStore
from app.main import app


class HistoryApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_file = Path(self.temp_dir.name) / "financial_data.json"
        self.original_store = routes.store
        routes.store = JsonStore(
            self.data_file,
            categories=DEFAULT_CATEGORIES,
            date_format="legacy",
        )
        self.client = TestClient(app)

    def tearDown(self) -> None:
        routes.store = self.original_store
        self.temp_dir.cleanup()

    def test_home_equity_and_bank_balances_preserve_legacy_accounts(self) -> None:
        for month, balances in [
            (1, {"Bank": 500, "Real Estate": 1000}),
            (2, {"BBVA": 200, "Home Equity": 40000}),
        ]:
            response = self.client.post("/api/v1/history/batch", json={
                "date": f"2026-{month:02}-15T10:00:00",
                "request_id": str(uuid4()),
                "balances": [{"category": key, "amount": amount} for key, amount in balances.items()],
            })
            self.assertEqual(response.status_code, 200, response.text)

        dashboard = self.client.post("/api/v1/analytics/dashboard", json={
            "interest_rates": {"Real Estate": 0.12, "Home Equity": 0.12},
        }).json()
        self.assertEqual(dashboard["latest"]["total"], 41700)
        self.assertEqual(dashboard["kpis"]["liquidity_total"], 700)
        self.assertEqual(dashboard["kpis"]["annual_passive_income"], 120)
        self.assertEqual(dashboard["snapshots"]["series"][0]["Total"], 1500)
        rows = {r["category"]: r for r in dashboard["projection"]["category_breakdown"]}
        self.assertEqual(rows["Home Equity"]["projected_balance"], 40000)
        self.assertEqual(rows["Home Equity"]["inferred_monthly_contribution"], 0)
        self.assertEqual(rows["Real Estate"]["current_balance"], 1000)

    def test_create_update_delete_history_entry(self) -> None:
        created = self.client.post(
            "/api/v1/history",
            json={
                "category": "Bank",
                "amount": 123.45,
                "date": "2026-04-07T12:30:00",
            },
        )
        self.assertEqual(created.status_code, 200)
        created_body = created.json()
        self.assertTrue(created_body["id"])

        history = self.client.get("/api/v1/history")
        self.assertEqual(history.status_code, 200)
        self.assertEqual(len(history.json()), 1)
        self.assertEqual(history.json()[0]["id"], created_body["id"])

        updated = self.client.patch(
            f"/api/v1/history/{created_body['id']}",
            json={
                "category": "Bank",
                "amount": 999.0,
                "date": "2026-04-08T09:15:00",
            },
        )
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(updated.json()["amount"], 999.0)

        deleted = self.client.delete(f"/api/v1/history/{created_body['id']}")
        self.assertEqual(deleted.status_code, 200)

        history_after_delete = self.client.get("/api/v1/history")
        self.assertEqual(history_after_delete.status_code, 200)
        self.assertEqual(history_after_delete.json(), [])

    def test_invalid_category_is_rejected(self) -> None:
        response = self.client.post(
            "/api/v1/history",
            json={
                "category": "Not Real",
                "amount": 10,
                "date": "2026-04-07T12:30:00",
            },
        )
        self.assertEqual(response.status_code, 400)

    def test_batch_saves_zero_and_retries_without_creating_duplicates(self) -> None:
        payload = {
            "date": "2026-04-07T12:30",
            "request_id": str(uuid4()),
            "balances": [
                {"category": "Bank", "amount": 1200.25},
                {"category": "Crypto", "amount": 0},
            ],
        }
        saved = self.client.post("/api/v1/history/batch", json=payload)
        retried = self.client.post("/api/v1/history/batch", json=payload)
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(retried.json(), saved.json())
        self.assertEqual(len(self.client.get("/api/v1/history").json()), 2)
        self.assertEqual(self.client.get("/api/v1/balances/latest").json()["total"], 1200.25)

    def test_batch_conflict_or_invalid_category_keeps_entire_history_unchanged(self) -> None:
        date = "2026-04-07T12:30"
        existing = self.client.post(
            "/api/v1/history", json={"category": "Bank", "amount": 90, "date": date}
        ).json()
        for category, status in (("Bank", 409), ("Not Real", 400)):
            with self.subTest(category=category):
                rejected = self.client.post("/api/v1/history/batch", json={
                    "date": date,
                    "request_id": str(uuid4()),
                    "balances": [
                        {"category": "Crypto", "amount": 20},
                        {"category": category, "amount": 10},
                    ],
                })
                self.assertEqual(rejected.status_code, status)
                self.assertEqual(self.client.get("/api/v1/history").json(), [existing])

    def test_missing_id_returns_not_found(self) -> None:
        patch_response = self.client.patch(
            "/api/v1/history/missing",
            json={
                "category": "Bank",
                "amount": 10,
                "date": "2026-04-07T12:30:00",
            },
        )
        delete_response = self.client.delete("/api/v1/history/missing")

        self.assertEqual(patch_response.status_code, 404)
        self.assertEqual(delete_response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
