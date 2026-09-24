from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset

from data.token_metadata import encode_document


class WikiOscarParquetDataset(IterableDataset):
    def __init__(
        self,
        data_dir: str,
        tokenizer,
        seq_len: int,
        text_column: str = "text",
        parquet_batch_size: int = 1024,
        repeat: bool = True,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.text_column = text_column
        self.parquet_batch_size = parquet_batch_size
        self.repeat = repeat

        all_files = sorted(p for p in self.data_dir.rglob("*.parquet") if p.is_file())
        if not all_files:
            raise FileNotFoundError(f"No .parquet files found under {self.data_dir}")

        self.files = all_files[rank::world_size]
        if not self.files:
            raise RuntimeError(f"Rank {rank} received no parquet files from {self.data_dir}")

    def _iter_documents(self) -> Iterator[str]:
        while True:
            for path in self.files:
                parquet_file = pq.ParquetFile(path)
                if self.text_column not in parquet_file.schema.names:
                    raise ValueError(f"Column {self.text_column!r} not found in {path}")
                for batch in parquet_file.iter_batches(
                    batch_size=self.parquet_batch_size,
                    columns=[self.text_column],
                ):
                    texts = batch.column(0).to_pylist()
                    for text in texts:
                        if isinstance(text, str) and text:
                            yield text
            if not self.repeat:
                break

    def __iter__(self):
        buffer: list[int] = []
        word_buffer: list[int] | None = []
        next_word_offset = 0
        for text in self._iter_documents():
            token_ids, word_ids, next_word_offset = encode_document(self.tokenizer, text, next_word_offset)
            buffer.extend(token_ids)
            if word_ids is None:
                word_buffer = None
            elif word_buffer is not None:
                word_buffer.extend(word_ids)
            while len(buffer) >= self.seq_len + 1:
                window = buffer[: self.seq_len + 1]
                del buffer[: self.seq_len]
                batch = {
                    "input_ids": torch.tensor(window[:-1], dtype=torch.long),
                    "targets": torch.tensor(window[1:], dtype=torch.long),
                }
                if word_buffer is not None:
                    word_window = word_buffer[: self.seq_len + 1]
                    del word_buffer[: self.seq_len]
                    batch["word_ids"] = torch.tensor(word_window[:-1], dtype=torch.long)
                yield batch
