"""Model registry / factory.

Selects between the gpt-oss and gemma4 architectures based on
``config["model"]["architecture"]``.
"""
from __future__ import annotations

from typing import Any

from torch import nn


def build_model(config: dict[str, Any]) -> nn.Module:
    model_cfg = config.get("model", {})
    arch = str(model_cfg.get("architecture", "")).lower()
    if arch in {"gpt_oss", "gpt-oss", "gptoss"}:
        from models.gpt_oss import GPTOSSForCausalLM

        return GPTOSSForCausalLM(config)
    if arch in {"gemma4", "gemma-4", "gemma_4"}:
        from models.gemma4 import Gemma4ForCausalLM

        return Gemma4ForCausalLM(config)
    raise ValueError(
        f"Unknown model.architecture: {arch!r}. "
        f"Supported: gpt_oss, gemma4"
    )
