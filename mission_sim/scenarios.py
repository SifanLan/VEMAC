"""Scenario loader. Variants are small recursive patches over a common map."""
from __future__ import annotations

import copy
import json
from pathlib import Path

SCENARIO_DIR = Path(__file__).resolve().parents[1] / "scenarios" / "multi_agent"
SCENARIOS = ("parallel", "shortcut", "split_after_crossing", "dock_failure", "dynamic_replan")


def _merge(base: dict, patch: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in patch.items():
        result[key] = _merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
    return result


def load_scenario(name_or_path: str | Path) -> dict:
    path = Path(name_or_path)
    if not path.is_file():
        if str(name_or_path) not in SCENARIOS:
            raise ValueError(f"Unknown scenario {name_or_path!s}; choose {', '.join(SCENARIOS)} or a JSON file")
        path = SCENARIO_DIR / f"{name_or_path}.json"
    return _load(path.resolve(), set())


def _load(path: Path, parents: set[Path]) -> dict:
    if path in parents:
        raise ValueError("Cyclic scenario inheritance")
    data = json.loads(path.read_text(encoding="utf-8"))
    extends = data.pop("extends", None)
    if extends:
        data = _merge(_load((path.parent / extends).resolve(), parents | {path}), data)
    return data
