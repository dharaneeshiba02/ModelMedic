"""Repair registry supporting single-line repair registration and capability filtering."""

from __future__ import annotations

from modelmedic.adapters.base import ModelAdapter
from modelmedic.repairs.base import BaseRepair
from modelmedic.types import FailureType


class RepairRegistry:
    """Registry mapping repair names to `BaseRepair` implementations."""

    def __init__(self) -> None:
        self._repairs: dict[str, BaseRepair] = {}

    def register(self, repair: BaseRepair, *, overwrite: bool = False) -> BaseRepair:
        """Register a `BaseRepair` instance under its `name`."""
        if not isinstance(repair, BaseRepair):
            raise TypeError(f"Expected BaseRepair instance, got {type(repair).__name__}.")
        if repair.name in self._repairs and not overwrite:
            raise ValueError(f"Repair '{repair.name}' is already registered.")
        self._repairs[repair.name] = repair
        return repair

    def get(self, repair_name: str) -> BaseRepair:
        """Retrieve a registered repair by name or raise KeyError."""
        if repair_name not in self._repairs:
            raise KeyError(
                f"Repair '{repair_name}' is not registered. Available: {sorted(self._repairs.keys())}"
            )
        return self._repairs[repair_name]

    def list_all(self) -> list[BaseRepair]:
        """Return all registered repairs in registration order."""
        return list(self._repairs.values())

    def for_failure_and_model(
        self,
        failure_type: FailureType,
        adapter: ModelAdapter,
    ) -> list[BaseRepair]:
        """Return repairs targeting `failure_type` that `adapter` can execute.

        Hides `REFITTABLE` repairs whenever `adapter` is `BLACK_BOX`.
        """
        return [
            repair
            for repair in self._repairs.values()
            if failure_type in repair.targets and repair.supports(adapter)
        ]

    def __contains__(self, repair_name: str) -> bool:
        return repair_name in self._repairs

    def __len__(self) -> int:
        return len(self._repairs)


DEFAULT_REGISTRY = RepairRegistry()


def register_repair(repair: BaseRepair, *, overwrite: bool = False) -> BaseRepair:
    """Register a repair in the default shared `RepairRegistry`."""
    return DEFAULT_REGISTRY.register(repair, overwrite=overwrite)
