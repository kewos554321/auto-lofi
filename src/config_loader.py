"""
Config loader：讀取 config.yaml，允許 env var 覆寫敏感欄位。
"""

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"
_cfg: dict | None = None


def get_config() -> dict:
    global _cfg
    if _cfg is None:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            _cfg = yaml.safe_load(f)
        _apply_env_overrides(_cfg)
    return _cfg


def _apply_env_overrides(cfg: dict) -> None:
    if v := os.environ.get("KLING_API_KEY"):
        cfg["kling"]["api_key"] = v
    if v := os.environ.get("KLING_API_SECRET"):
        cfg["kling"]["api_secret"] = v
