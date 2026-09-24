from __future__ import annotations

import random
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq
import torch
from datasets import load_dataset
from torch.utils.data import IterableDataset

from data.hf_stream import render_text
from data.token_metadata import encode_document


def iter_parquet_documents(
    data_dir: str,
    text_fields: list[str],
    parquet_batch_size: int,
    joiner: str,
    rank: int,
    world_size: int,
    repeat: bool,
) -> Iterator[str]:
    files = sorted(p for p in Path(data_dir).rglob("*.parquet") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .parquet files found under {data_dir}")
    files = files[rank::world_size]
    if not files:
        raise RuntimeError(f"Rank {rank} received no parquet files from {data_dir}")
    while True:
        for path in files:
            parquet_file = pq.ParquetFile(path)
            missing = [field for field in text_fields if field not in parquet_file.schema.names]
            if missing:
                raise ValueError(f"Columns {missing!r} not found in {path}")
            for batch in parquet_file.iter_batches(batch_size=parquet_batch_size, columns=text_fields):
                rows = batch.to_pylist()
                for row in rows:
                    text = render_text(row, text_fields, joiner)
                    if text:
                        yield text
        if not repeat:
            break


def iter_text_documents(
    data_dir: str,
    text_chunk_size: int,
    rank: int,
    world_size: int,
    repeat: bool,
) -> Iterator[str]:
    files = sorted(p for p in Path(data_dir).rglob("*.txt") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .txt files found under {data_dir}")
    files = files[rank::world_size]
    if not files:
        raise RuntimeError(f"Rank {rank} received no text files from {data_dir}")
    while True:
        for path in files:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                while True:
                    chunk = handle.read(text_chunk_size)
                    if not chunk:
                        break
                    chunk = chunk.strip()
                    if chunk:
                        yield chunk
        if not repeat:
            break


def iter_hf_documents(
    repo_id: str,
    config_name: str | None,
    split: str,
    text_fields: list[str],
    joiner: str,
    rank: int,
    world_size: int,
    repeat: bool,
) -> Iterator[str]:
    while True:
        dataset = load_dataset(repo_id, config_name, split=split, streaming=True)
        dataset = dataset.shard(num_shards=world_size, index=rank)
        yielded = False
        for row in dataset:
            text = render_text(row, text_fields, joiner)
            if text:
                yielded = True
                yield text
        if not yielded:
            raise RuntimeError(f"No usable rows found in {repo_id}:{split}")
        if not repeat:
            break


class MixedSourceDataset(IterableDataset):
    def __init__(
        self,
        sources: list[dict],
        tokenizer,
        seq_len: int,
        repeat: bool = True,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.sources = sources
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.repeat = repeat
        self.rank = rank
        self.world_size = world_size
        self.seed = seed

    def _source_iter(self, source: dict) -> Iterator[str]:
        source_type = source["type"]
        text_fields = source.get("text_fields") or [source.get("text_column", "text")]
        joiner = source.get("join_text_fields_with", "\n\n")
        if source_type == "parquet":
            return iter_parquet_documents(
                data_dir=source["data_dir"],
                text_fields=text_fields,
                parquet_batch_size=int(source.get("parquet_batch_size", 1024)),
                joiner=joiner,
                rank=self.rank,
                world_size=self.world_size,
                repeat=self.repeat,
            )
        if source_type == "text":
            return iter_text_documents(
                data_dir=source["data_dir"],
                text_chunk_size=int(source.get("text_chunk_size", 1_000_000)),
                rank=self.rank,
                world_size=self.world_size,
                repeat=self.repeat,
            )
        if source_type == "hf":
            return iter_hf_documents(
                repo_id=source["repo_id"],
                config_name=source.get("config_name"),
                split=source.get("split", "train"),
                text_fields=text_fields,
                joiner=joiner,
                rank=self.rank,
                world_size=self.world_size,
                repeat=self.repeat,
            )
        raise ValueError(f"Unknown source type: {source_type}")

    def __iter__(self):
        rng = random.Random(self.seed + self.rank)
        iterators = [self._source_iter(source) for source in self.sources]
        weights = [float(source.get("weight", 1.0)) for source in self.sources]
        buffer: list[int] = []
        word_buffer: list[int] | None = []
        next_word_offset = 0

        active = list(range(len(iterators)))
        while active:
            source_idx = rng.choices(active, weights=[weights[i] for i in active], k=1)[0]
            try:
                text = next(iterators[source_idx])
            except StopIteration:
                active.remove(source_idx)
                continue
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
