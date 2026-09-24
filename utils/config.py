from __future__ import annotations

from copy import deepcopy

import yaml


def deep_merge(base: dict, update: dict) -> dict:
    merged = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_and_merge_configs(paths: list[str]) -> dict:
    config: dict = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        config = deep_merge(config, loaded)
    return config

