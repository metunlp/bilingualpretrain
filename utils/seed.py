from __future__ import annotations

import random

import torch


def set_seed(seed: int, rank: int = 0) -> None:
    final_seed = seed + rank
    random.seed(final_seed)
    torch.manual_seed(final_seed)
    torch.cuda.manual_seed_all(final_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
