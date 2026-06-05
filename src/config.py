from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load project configuration.

    The repository config is JSON-formatted YAML, so it works without PyYAML.
    If users later switch to standard YAML syntax, PyYAML is used when present.
    """

    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                "config.yaml is not valid JSON. Install PyYAML or keep config.yaml JSON-compatible."
            ) from exc
        return yaml.safe_load(text)


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]
