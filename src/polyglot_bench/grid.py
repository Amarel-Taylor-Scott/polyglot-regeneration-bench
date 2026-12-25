"""Declarative NodeGrid loader, bounds validation, and lifecycle ledger."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


class GridConfigError(ValueError):
    """Raised when a benchmark grid configuration or transition is invalid."""


class GridLedger:
    """Data-driven lifecycle transition ledger for benchmark grid cells."""

    def __init__(self, transitions: dict[str, list[str]]) -> None:
        self._transitions = transitions
        self._history: list[dict[str, str]] = []

    def can_transition(self, current_state: str, next_state: str) -> bool:
        allowed = self._transitions.get(current_state, [])
        return next_state in allowed

    def transition(self, cell_id: str, current_state: str, next_state: str, reason: str) -> str:
        if not self.can_transition(current_state, next_state):
            raise GridConfigError(
                f"Disallowed ledger transition for {cell_id}: {current_state} -> {next_state}"
            )
        self._history.append(
            {
                "cell_id": cell_id,
                "from_state": current_state,
                "to_state": next_state,
                "reason": reason,
            }
        )
        return next_state

    @property
    def history(self) -> list[dict[str, str]]:
        return list(self._history)


class BenchGrid:
    """Declarative configuration settings grid for reproducible evaluation."""

    def __init__(self, raw: dict[str, Any], source_path: Path) -> None:
        self._raw = raw
        self._source_path = source_path
        self.ledger = GridLedger(raw.get("ledger_transitions", {}))
        self._validate_active_cell()

    @classmethod
    def load(cls, path: Path) -> "BenchGrid":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(payload, path)

    @property
    def source_path(self) -> Path:
        return self._source_path

    @property
    def generation(self) -> int:
        return int(self._raw["generation"])

    @property
    def active_cell_id(self) -> str:
        return str(self._raw["active_cell_id"])

    def cell(self, cell_id: str | None = None) -> dict[str, Any]:
        cid = cell_id or self.active_cell_id
        cells = self._raw.get("cells", {})
        if cid not in cells:
            raise GridConfigError(f"Unknown grid cell: {cid}")
        return cells[cid]

    def const(self, key: str) -> Any:
        constants = self._raw.get("runtime_constants", {})
        if key not in constants:
            raise GridConfigError(f"Missing runtime constant: {key}")
        return constants[key]

    def axis(self, name: str) -> list[Any]:
        axes = self._raw.get("axes", {})
        if name not in axes:
            raise GridConfigError(f"Missing axis: {name}")
        return list(axes[name])

    def study_cells(self) -> list[dict[str, Any]]:
        return list(self._raw.get("study_cells", []))

    def _validate_active_cell(self) -> None:
        active = self.cell()
        bounds = self._raw.get("parameter_bounds", {})
        for param, spec in bounds.items():
            if param not in active:
                continue
            val = active[param]
            low = spec["low"]
            high = spec["high"]
            if val < low or val > high:
                raise GridConfigError(
                    f"Parameter {param}={val} out of bounds [{low}, {high}]"
                )

    def auto_expand_bound(self, param: str, observed_optimum: float) -> dict[str, Any]:
        """Expand a parameter bound into a new grid generation when saturated."""
        bounds = self._raw.get("parameter_bounds", {})
        if param not in bounds:
            raise GridConfigError(f"Unknown bounded parameter: {param}")
        updated = copy.deepcopy(self._raw)
        spec = updated["parameter_bounds"][param]
        step = spec["auto_expand_step"]
        expanded = False
        if observed_optimum >= spec["high"]:
            spec["high"] = spec["high"] + step
            expanded = True
        elif observed_optimum <= spec["low"]:
            spec["low"] = spec["low"] - step
            expanded = True
        if expanded:
            updated["generation"] = int(updated["generation"]) + 1
        return updated
