"""Resolve portable policy and robot roots without importing the simulator."""

from __future__ import annotations

import os
from pathlib import Path

_SOURCE_ROOT = Path(__file__).resolve().parents[2]
_SUBMISSION_ROOT = Path(__file__).resolve().parents[4]


def policy_path(robot: str, filename: str) -> str:
    """Resolve a bundled or user-supplied policy in the profile catalogue."""
    root = Path(os.environ.get("VEMAC_POLICY_ROOT", _SUBMISSION_ROOT / "assets" / "policies")).expanduser()
    return str((root / robot / filename).resolve())


def robot_root() -> str:
    """Keep original URDF/mesh references relative to the selected robot root."""
    root = Path(os.environ.get("VEMAC_ROBOT_ROOT", _SOURCE_ROOT / "data" / "robots")).expanduser()
    return str(root.resolve())
