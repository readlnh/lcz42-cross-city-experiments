"""JSON output for model runs and predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_json(obj: dict[str, Any], path: str | Path) -> None:
    """Write stable, human-readable JSON and create its parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
