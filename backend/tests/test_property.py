import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient

from app.analytics.property import Home, Portfolio, PropertyPlan
from app.api import routes
from app.data.json_store import JsonStore
from app.main import app


def example(**kwargs):
    return Home(signed="2024-12-15", purchase=150000, appraisal=155000,
                principal=120000, rate=3, months=360, payment=505.92,
                adjustment=145.35, postage=0.96, fein_total=185000,
                itp=0, closing=2000, **kwargs)


class PlanTests(unittest.TestCase):
    def test_schedule(self):
        plan = PropertyPlan(example(), date(2025, 1, 30), 1)
        self.assertEqual(len(plan.rows), 361)
        self.assertEqual(plan.rows[0]["total"], 146.31)
        self.assertEqual(plan.rows[1]["interest"], 300)
        self.assertEqual(plan.rows[1]["principal"], 205.92)
        self.assertEqual(plan.rows[2]["date"], date(2025, 2, 28))
        self.assertEqual(plan.rows[-1]["debt"], 0)
        self.assertEqual(plan.debt, 120000)
        self.assertEqual(plan.equity_at(date(2025, 1, 31)), 35205.92)
        self.assertEqual(plan.equity_at(date(2060, 1, 1)), 155000)

    def test_events_and_growth(self):
        plan = PropertyPlan(example(growth=2, changes=[
            dict(date="2025-01-03", kind="extra", amount=20000),
            dict(date="2025-01-31", kind="balance", amount=99700),
            dict(date="2025-02-01", kind="valuation", amount=160000),
        ]), date(2025, 2, 1), 1)
        self.assertEqual(plan.rows[1]["interest"], 250)
        self.assertEqual(plan.rows[2]["interest"], 249.25)
        self.assertEqual(plan.history[0].amount, 35000)
        self.assertEqual(plan.history[-1].amount, 60300)
        self.assertLess(len(plan.rows), 361)
        self.assertGreater(plan.equity_at(date(2026, 2, 1)), 65000)

    def test_invalid_paydown(self):
        with self.assertRaises(ValueError):
            PropertyPlan(example(changes=[dict(date="2025-01-01", kind="extra", amount=125000)]),
                         date(2025, 1, 1), 1)

    def test_without_mortgage(self):
        home = Home(name="Local", signed="2024-01-10", purchase=80000, appraisal=90000, growth=3)
        plan = PropertyPlan(home, date(2025, 1, 10), 1)
        self.assertEqual((plan.rows, plan.debt, plan.history[-1].amount), ([], 0, 90000))
        self.assertGreater(plan.equity_at(date(2026, 1, 10)), 92000)
        self.assertGreater(plan.points[-1]["value"], plan.points[0]["value"])
        self.assertAlmostEqual(plan.estimate, 92700, delta=10)
        with self.assertRaises(ValueError):
            PropertyPlan(home.model_copy(update={"changes": example(
                changes=[dict(date="2024-05-01", kind="extra", amount=10)]).changes}), date(2025, 1, 10), 1)

    def test_no_adjustment_skips_the_partial_month(self):
        plan = PropertyPlan(example().model_copy(update={"adjustment": 0}), date(2025, 1, 30), 1)
        self.assertEqual(len(plan.rows), 360)
        self.assertEqual(plan.rows[0]["date"], date(2025, 1, 31))

    def test_portfolio_adds_owned_shares(self):
        today = date(2025, 2, 10)
        first = PropertyPlan(example(), today, 1)
        half = PropertyPlan(Home(signed="2025-01-15", purchase=80000, appraisal=100000, ownership=50), today, 1)
        both = Portfolio([first, half])
        amounts = [(e.date.date(), e.amount) for e in both.history]
        self.assertEqual(amounts, [(date(2024, 12, 15), 35000), (date(2024, 12, 31), 35000),
                                   (date(2025, 1, 15), 85000), (date(2025, 1, 31), 85205.92)])
        self.assertEqual(both.debt, first.debt)
        self.assertEqual(both.equity_at(today), 85205.92)
        self.assertEqual(both.unseen_payments(["2024-11"]), 506.88)
        self.assertEqual(both.unseen_payments(["2024-11", "2025-01"]), 0)


class PropertyApiTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(setattr, routes, "store", routes.store)
        self.folder = Path(directory.name)
        self.file = self.folder / "example.json"
        self.store = routes.store = JsonStore(self.file)
        self.client = TestClient(app)

    def dashboard(self, **body):
        response = self.client.post("/api/v1/analytics/dashboard", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def add(self, home):
        response = self.client.post("/api/v1/properties", json={"home": home})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_dashboard_and_save(self):
        client, store = self.client, self.store
        client.post("/api/v1/history", json={"date": "2024-11-01", "amount": 30000, "category": "Bank"})
        original = store.load_history()
        data = example().model_dump(mode="json")
        path = "/api/v1/properties/" + self.add(data)["id"]
        response = self.dashboard()
        self.assertEqual(response["latest"]["gross"], round(response["latest"]["total"] + response["latest"]["debt"], 2))
        self.assertEqual(response["kpis"]["liquidity_total"], 30000)
        self.assertEqual(response["kpis"]["annual_passive_income"], 0)
        self.assertEqual(response["latest"]["total"], client.get("/api/v1/balances/latest").json()["total"])
        self.assertEqual(response["snapshots"]["series"][0]["Total"], 30000)
        self.assertEqual(response["monthly"]["inferred_contributions"]["total"], 0)
        self.assertEqual(client.post("/api/v1/history", json={"category": "Home Equity", "amount": 42}).status_code, 400)
        update = {"home": {**data, "rent": 800}, "revision": 1}
        self.assertEqual(client.put(path, json=update).status_code, 200)
        self.assertEqual(client.put(path, json=update).status_code, 409)
        self.assertEqual(client.put("/api/v1/properties/missing", json=update).status_code, 404)
        self.assertEqual(store.load_raw()["properties"][0]["versions"][1]["rent"], 800)
        self.assertEqual(store.load_history(), original)

    def test_legacy_home_is_backed_up_and_becomes_the_first_property(self):
        home = example().model_dump(mode="json")
        for key in ("name", "bank", "ownership"):
            del home[key]
        legacy = {"history": [], "property_versions": [home, {**home, "rent": 500}]}
        self.file.write_text(json.dumps(legacy), encoding="utf-8")

        report = self.dashboard()["properties"][0]
        self.assertEqual((report["home"]["name"], report["home"]["bank"], report["revision"]), ("Mi vivienda", "BBVA", 2))
        self.assertEqual(json.loads(self.file.read_text(encoding="utf-8")), legacy)

        self.add(Home(name="Local", signed="2024-01-10", purchase=80000, appraisal=90000).model_dump(mode="json"))
        backups = list(self.folder.glob("example.backup-*.json"))
        self.assertEqual([json.loads(b.read_text(encoding="utf-8")) for b in backups], [legacy])
        raw = self.store.load_raw()
        self.assertNotIn("property_versions", raw)
        self.assertEqual([len(p["versions"]) for p in raw["properties"]], [2, 1])
        names = [p["home"]["name"] for p in self.dashboard()["properties"]]
        self.assertEqual(names, ["Mi vivienda", "Local"])

    def test_delete_and_restore(self):
        path = "/api/v1/properties/" + self.add(example().model_dump(mode="json"))["id"]
        total = self.dashboard()["latest"]["total"]
        self.assertEqual(self.client.delete(path).status_code, 204)
        self.assertFalse(self.dashboard()["has_data"])
        self.assertEqual(self.client.post(path + "/restore").status_code, 204)
        self.assertEqual(self.dashboard()["latest"]["total"], total)

    def test_manual_contribution_replaces_the_automatic_one(self):
        for day, bank, crypto in (("2026-01-31", 1000, 5000), ("2026-02-28", 6000, 0)):
            for category, amount in (("Bank", bank), ("Crypto", crypto)):
                self.client.post("/api/v1/history", json={"date": day + "T10:00:00", "category": category, "amount": amount})
        rates = {"Bank": 0, "Crypto": 0}

        automatic = self.dashboard(interest_rates=rates, projection_years=1)["projection"]
        self.assertEqual(automatic["summary"][0]["total"], 66000)
        self.assertEqual(automatic["warnings"]["unapplied_outflows"], [{"category": "Crypto", "monthly": 5000}])

        manual = self.dashboard(interest_rates=rates, projection_years=1, contributions={"Bank": 100})["projection"]
        self.assertEqual(manual["summary"][0]["total"], 7200)
        self.assertEqual(manual["warnings"]["unapplied_outflows"], [])
        bank = next(r for r in manual["category_breakdown"] if r["category"] == "Bank")
        self.assertEqual((bank["inferred_monthly_contribution"], bank["manual_contribution"]), (5000, 100))

    def test_projection_settings_are_remembered(self):
        path = "/api/v1/settings/projection"
        self.assertIsNone(self.client.get(path).json())
        value = {"years": 10, "lookback_months": 3, "rates": {"Bank": 0.01}, "contributions": {"Bank": 250}}
        self.assertEqual(self.client.put(path, json=value).status_code, 200)
        self.assertEqual(self.client.get(path).json(), value)
        self.assertEqual(self.client.put(path, json={**value, "years": 0}).status_code, 422)
