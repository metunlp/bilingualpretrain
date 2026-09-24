from __future__ import annotations

from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import IterableDataset


class TextChunkDataset(IterableDataset):
    def __init__(
        self,
        data_dir: str,
        tokenizer,
        seq_len: int,
        text_chunk_size: int = 1_000_000,
        repeat: bool = True,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.text_chunk_size = text_chunk_size
        self.repeat = repeat
        all_files = sorted(p for p in self.data_dir.rglob("*.txt") if p.is_file())
        if not all_files:
            raise FileNotFoundError(f"No .txt files found under {self.data_dir}")
        self.files = all_files[rank::world_size]
        if not self.files:
            raise RuntimeError(f"Rank {rank} received no files from {self.data_dir}")

    def _iter_token_ids(self) -> Iterator[int]:
        while True:
            for path in self.files:
                with path.open("r", encoding="utf-8", errors="replace") as handle:
                    while True:
                        chunk = handle.read(self.text_chunk_size)
                        if not chunk:
                            break
                        for token_id in self.tokenizer.encode(chunk):
                            yield token_id
            if not self.repeat:
                break

    def __iter__(self):
        buffer = []
        for token_id in self._iter_token_ids():
            buffer.append(token_id)
            while len(buffer) >= self.seq_len + 1:
                window = buffer[: self.seq_len + 1]
                del buffer[: self.seq_len]
                input_ids = torch.tensor(window[:-1], dtype=torch.long)
                targets = torch.tensor(window[1:], dtype=torch.long)
                yield {"input_ids": input_ids, "targets": targets}
