"""Config loading, path resolution and logging."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"


class Config(dict):
    """Dict with attribute access and dotted lookups: cfg.get_path('economics.lgd')."""

    __getattr__ = dict.get

    def __init__(self, data: dict):
        super().__init__(data)
        for key, value in self.items():
            if isinstance(value, dict):
                self[key] = Config(value)

    def dotted(self, path: str, default: Any = None) -> Any:
        node: Any = self
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path or os.environ.get("LOANWISE_CONFIG", DEFAULT_CONFIG))
    with open(path, "r", encoding="utf-8") as fh:
        return Config(yaml.safe_load(fh))


def resolve(relative: str | Path) -> Path:
    """Resolve a config-relative path against the project root."""
    relative = Path(relative)
    return relative if relative.is_absolute() else PROJECT_ROOT / relative


def ensure_dir(path: str | Path) -> Path:
    path = resolve(path)
    target = path if path.suffix == "" else path.parent
    target.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj: Any, path: str | Path) -> Path:
    path = ensure_dir(path)

    def _fallback(o: Any):
        if hasattr(o, "item"):
            return o.item()
        if hasattr(o, "tolist"):
            return o.tolist()
        return str(o)

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_fallback)
    return path


def load_json(path: str | Path) -> Any:
    with open(resolve(path), "r", encoding="utf-8") as fh:
        return json.load(fh)


def get_logger(name: str = "loanwise") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                              datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def banner(text: str, logger: logging.Logger | None = None) -> None:
    logger = logger or get_logger()
    line = "=" * 68
    logger.info(line)
    logger.info(text)
    logger.info(line)
