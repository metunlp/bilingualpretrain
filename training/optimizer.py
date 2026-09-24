from __future__ import annotations

import torch


def build_optimizer(model: torch.nn.Module, config: dict) -> torch.optim.Optimizer:
    training_cfg = config["training"]
    weight_decay = training_cfg.get("weight_decay", 0.1)
    lr = training_cfg["lr"]
    betas = tuple(training_cfg.get("betas", [0.9, 0.95]))

    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and "norm" not in name.lower():
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=betas,
    )

