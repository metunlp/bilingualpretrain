from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import IterableDataset


class BinaryDataset(IterableDataset):
    """Reads pre-tokenized uint32 .bin files produced by tokenize.py."""

    def __init__(
        self,
        data_dir: str,
        seq_len: int,
        repeat: bool = True,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.repeat = repeat
        all_files = sorted(Path(data_dir).expanduser().rglob("*.bin"))
        if not all_files:
            raise FileNotFoundError(f"No .bin files found under {data_dir}")
        self.files = all_files[rank::world_size]
        if not self.files:
            raise RuntimeError(f"Rank {rank} received no files from {data_dir}")

    def __iter__(self):
        seq = self.seq_len
        while True:
            for path in self.files:
                tokens = np.memmap(path, dtype=np.uint32, mode="r")
                n = (len(tokens) - 1) // seq * seq
                for i in range(0, n, seq):
                    chunk = tokens[i : i + seq + 1].astype(np.int64)
                    yield {
                        "input_ids": torch.from_numpy(chunk[:-1].copy()),
                        "targets": torch.from_numpy(chunk[1:].copy()),
                    }
            if not self.repeat:
                break


class MultiBinaryDataset(IterableDataset):
    """Probabilistic interleaving of multiple pre-tokenized binary sources.

    Her adımda seed'li RNG ile hangi kaynaktan çekileceğine karar verir.
    sources = [{"path": "...", "weight": 0.8}, {"path": "...", "weight": 0.2}]
    """

    def __init__(
        self,
        sources: list[dict],
        seq_len: int,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        super().__init__()
        self.datasets = []
        weights = []
        for src in sources:
            ds = BinaryDataset(
                data_dir=src["path"],
                seq_len=seq_len,
                repeat=True,
                rank=rank,
                world_size=world_size,
            )
            self.datasets.append(ds)
            weights.append(float(src.get("weight", 1.0)))
        total = sum(weights)
        self.probs = [w / total for w in weights]
        self.seed = seed
        self.rank = rank

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.rank)
        iters = [iter(ds) for ds in self.datasets]
        while True:
            idx = int(rng.choice(len(iters), p=self.probs))
            yield next(iters[idx])
