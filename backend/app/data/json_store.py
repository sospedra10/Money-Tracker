from __future__ import annotations

import json
import math
import os
import shutil
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal


# Persisted keys stay stable: Bank is ImaginBank and Real Estate is Reental.
DEFAULT_CATEGORIES: list[str] = [
    "Bank",
    "BBVA",
    "Remuneration Account",
    "ETFs and Stocks",
    "Real Estate",
    "Home Equity",
    "Crypto",
    "Reenlever",
    "Staking",
    "Others",
]

INVESTMENT_CATEGORIES: list[str] = [
    "Remuneration Account",
    "Real Estate",
    "ETFs and Stocks",
    "Bank",
    "BBVA",
    "Reenlever",
    "Staking",
]

NON_INVESTMENT_CATEGORIES: list[str] = ["Crypto", "Others", "Home Equity"]

RISK_LIQUIDITY_PROFILE: dict[str, dict[str, float]] = {
    "BBVA": {"risk": 1, "liquidity": 5, "expected_return": 0.00},
    "Home Equity": {"risk": 3, "liquidity": 1, "expected_return": 0.00},
    "Bank": {"risk": 1, "liquidity": 5, "expected_return": 0.00},
    "Remuneration Account": {"risk": 1, "liquidity": 4, "expected_return": 0.02},
    "ETFs and Stocks": {"risk": 4, "liquidity": 4, "expected_return": 0.065},
    "Real Estate": {"risk": 3, "liquidity": 2, "expected_return": 0.11},
    "Crypto": {"risk": 5, "liquidity": 3, "expected_return": 0.15},
    "Reenlever": {"risk": 4, "liquidity": 4, "expected_return": 0.11},
    "Staking": {"risk": 3, "liquidity": 3, "expected_return": 0.03},
    "Others": {"risk": 2, "liquidity": 3, "expected_return": 0.02},
}

VOLATILITY_ASSUMPTIONS: dict[str, float] = {
    "Bank": 0.01,
    "BBVA": 0.01,
    "Home Equity": 0.0,
    "Remuneration Account": 0.02,
    "ETFs and Stocks": 0.18,
    "Real Estate": 0.12,
    "Crypto": 0.60,
    "Reenlever": 0.18,
    "Staking": 0.25,
    "Others": 0.10,
}


DateFormat = Literal["legacy", "iso"]


@dataclass(frozen=True)
class HistoryEntry:
    id: str
    date: datetime
    category: str
    amount: float


class BatchConflict(ValueError):
    pass


class JsonStore:
    def __init__(
        self,
        data_file: Path,
        *,
        categories: list[str] | None = None,
        date_format: DateFormat = "legacy",
    ) -> None:
        self._data_file = Path(data_file)
        self._categories = categories or DEFAULT_CATEGORIES
        self._date_format = date_format
        self._lock = threading.Lock()

        self._ensure_file()

    @property
    def categories(self) -> list[str]:
        return list(self._categories)

    def _ensure_file(self) -> None:
        self._data_file.parent.mkdir(parents=True, exist_ok=True)
        if self._data_file.exists():
            return
        self._atomic_write({"history": []})

    def _parse_date(self, value: Any) -> datetime:
        if isinstance(value, datetime):
            return value
        if not isinstance(value, str):
            raise ValueError("Invalid date")
        try:
            return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return datetime.fromisoformat(value)

    def _format_date(self, value: datetime) -> str:
        if self._date_format == "iso":
            return value.isoformat(timespec="seconds")
        return value.strftime("%Y-%m-%d %H:%M:%S")

    def _atomic_write(self, payload: dict[str, Any]) -> None:
        tmp_path = self._data_file.with_suffix(self._data_file.suffix + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=4, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, self._data_file)

    def _upgrade_history_ids_unlocked(self, payload: dict[str, Any]) -> bool:
        history = payload.setdefault("history", [])
        changed = False
        for item in history:
            if not isinstance(item, dict):
                continue
            if not item.get("id"):
                item["id"] = uuid.uuid4().hex
                changed = True
        return changed

    def load_raw(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_file()
            with open(self._data_file, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if self._upgrade_history_ids_unlocked(payload):
                self._atomic_write(payload)
            return payload

    def _load_raw_unlocked(self) -> dict[str, Any]:
        self._ensure_file()
        with open(self._data_file, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self._upgrade_history_ids_unlocked(payload)
        return payload

    def _deserialize_entry(self, item: dict[str, Any]) -> HistoryEntry:
        entry_id = str(item.get("id") or "")
        if not entry_id:
            raise ValueError("Missing id")
        return HistoryEntry(
            id=entry_id,
            date=self._parse_date(item.get("date")),
            category=str(item.get("category")),
            amount=float(item.get("amount")),
        )

    def _validate_entry(self, entry: HistoryEntry) -> None:
        if entry.category not in self._categories:
            raise ValueError(f"Unknown category: {entry.category}")
        if not math.isfinite(entry.amount) or entry.amount < 0:
            raise ValueError("Amount must be >= 0")

    @staticmethod
    def _properties(data: dict[str, Any]) -> list[dict[str, Any]]:
        """Stored properties. Files from the single-home version are read as one property."""
        if "properties" in data:
            return data["properties"]
        legacy = data.get("property_versions")
        if not legacy:
            return []
        named = [{"name": "Mi vivienda", "bank": "BBVA", **version} for version in legacy]
        return [{"id": "property-1", "versions": named}]

    def _has_properties(self, data: dict[str, Any]) -> bool:
        return any(not item.get("deleted") for item in self._properties(data))

    def load_properties(self) -> list[dict[str, Any]]:
        return [item for item in self._properties(self.load_raw()) if not item.get("deleted")]

    def _write_properties(self, data: dict[str, Any], properties: list[dict[str, Any]]) -> None:
        if "property_versions" in data:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            shutil.copy2(self._data_file, self._data_file.with_name(f"{self._data_file.stem}.backup-{stamp}.json"))
            del data["property_versions"]
        data["properties"] = properties
        self._atomic_write(data)

    def _check_no_manual_equity(self, data: dict[str, Any]) -> None:
        if any(row.get("category") == "Home Equity" for row in data["history"]):
            raise BatchConflict("Ya hay saldos manuales de Real Estate. Elimínalos en Historial antes de añadir inmuebles.")

    def add_property(self, home: dict[str, Any]) -> str:
        with self._lock:
            data = self._load_raw_unlocked()
            self._check_no_manual_equity(data)
            item = {"id": uuid.uuid4().hex, "versions": [home]}
            self._write_properties(data, [*self._properties(data), item])
            return item["id"]

    def _find_property(self, data: dict[str, Any], property_id: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        properties = self._properties(data)
        for item in properties:
            if item["id"] == property_id:
                return properties, item
        raise KeyError(property_id)

    def update_property(self, property_id: str, home: dict[str, Any], revision: int) -> None:
        with self._lock:
            data = self._load_raw_unlocked()
            properties, item = self._find_property(data, property_id)
            if item.get("deleted") or len(item["versions"]) != revision:
                raise BatchConflict("Hay cambios más recientes. Recarga antes de editar.")
            self._check_no_manual_equity(data)
            item["versions"].append(home)
            self._write_properties(data, properties)

    def set_property_deleted(self, property_id: str, deleted: bool) -> None:
        """Deleted properties stay in the file so that the user can undo it."""
        with self._lock:
            data = self._load_raw_unlocked()
            properties, item = self._find_property(data, property_id)
            if not deleted:
                self._check_no_manual_equity(data)
            item["deleted"] = deleted
            self._write_properties(data, properties)

    def load_projection_settings(self) -> dict[str, Any] | None:
        return self.load_raw().get("projection_settings")

    def save_projection_settings(self, value: dict[str, Any]) -> None:
        with self._lock:
            data = self._load_raw_unlocked()
            data["projection_settings"] = value
            self._atomic_write(data)

    def load_history(self) -> list[HistoryEntry]:
        raw = self.load_raw()
        history = raw.get("history") or []
        entries: list[HistoryEntry] = []
        for item in history:
            try:
                entries.append(self._deserialize_entry(item))
            except Exception:
                continue
        return entries

    def append_entry(self, entry: HistoryEntry) -> HistoryEntry:
        return self._append_entries([entry], batch=False)[0]

    def append_balances(self, entries: list[HistoryEntry]) -> list[HistoryEntry]:
        if len({entry.category for entry in entries}) != len(entries):
            raise ValueError("Cada categoría solo puede aparecer una vez.")
        return self._append_entries(entries, batch=True)

    def _append_entries(self, entries: list[HistoryEntry], *, batch: bool) -> list[HistoryEntry]:
        stored = [
            HistoryEntry(
                id=entry.id or uuid.uuid4().hex,
                date=self._parse_date(self._format_date(entry.date)) if batch else entry.date,
                category=entry.category,
                amount=float(entry.amount),
            )
            for entry in entries
        ]
        for entry in stored:
            self._validate_entry(entry)

        with self._lock:
            data = self._load_raw_unlocked()
            history = data.setdefault("history", [])
            if self._has_properties(data) and any(e.category == "Home Equity" for e in stored):
                raise ValueError("Actualiza Real Estate en Inmuebles.")
            if batch:
                request_prefix = stored[0].id.rsplit(":", 1)[0] + ":"
                previous = {
                    self._deserialize_entry(item)
                    for item in history
                    if isinstance(item, dict) and str(item.get("id", "")).startswith(request_prefix)
                }
                if previous:
                    if previous != set(stored):
                        raise BatchConflict("Este registro ya se guardó con otros valores.")
                    return stored

                date_key = self._format_date(stored[0].date)
                categories = {entry.category for entry in stored}
                for item in history:
                    if not isinstance(item, dict) or item.get("category") not in categories:
                        continue
                    try:
                        existing_date = self._format_date(self._parse_date(item.get("date")))
                    except ValueError:
                        continue
                    if existing_date == date_key:
                        raise BatchConflict("Ya hay un saldo para esta fecha y hora. Edítalo en Historial o elige otra hora.")

            history.extend(
                {
                    "id": entry.id,
                    "date": self._format_date(entry.date),
                    "category": entry.category,
                    "amount": entry.amount,
                }
                for entry in stored
            )
            self._atomic_write(data)
        return stored

    def update_entry(self, entry: HistoryEntry) -> HistoryEntry:
        if not entry.id:
            raise ValueError("Missing id")
        self._validate_entry(entry)

        with self._lock:
            data = self._load_raw_unlocked()
            if self._has_properties(data) and entry.category == "Home Equity":
                raise ValueError("Actualiza Real Estate en Inmuebles.")
            history = data.setdefault("history", [])
            for item in history:
                if str(item.get("id")) != entry.id:
                    continue
                item["date"] = self._format_date(entry.date)
                item["category"] = entry.category
                item["amount"] = float(entry.amount)
                self._atomic_write(data)
                return entry
        raise KeyError(entry.id)

    def delete_entry(self, entry_id: str) -> HistoryEntry:
        with self._lock:
            data = self._load_raw_unlocked()
            history = data.setdefault("history", [])
            for index, item in enumerate(history):
                if str(item.get("id")) != entry_id:
                    continue
                removed = self._deserialize_entry(item)
                del history[index]
                self._atomic_write(data)
                return removed
        raise KeyError(entry_id)
