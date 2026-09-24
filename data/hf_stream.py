from __future__ import annotations

from typing import Iterator

import torch
from datasets import load_dataset
from torch.utils.data import IterableDataset

from data.token_metadata import encode_document


def render_text(record: dict, text_fields: list[str], joiner: str = "\n\n") -> str | None:
    parts = []
    for field in text_fields:
        value = record.get(field)
        if isinstance(value, str):
            value = value.strip()
            if value:
                parts.append(value)
    if not parts:
        return None
    return joiner.join(parts)


class HuggingFaceStreamingDataset(IterableDataset):
    def __init__(
        self,
        repo_id: str,
        tokenizer,
        seq_len: int,
        split: str = "train",
        config_name: str | None = None,
        text_fields: list[str] | None = None,
        join_text_fields_with: str = "\n\n",
        repeat: bool = True,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        super().__init__()
        self.repo_id = repo_id
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.split = split
        self.config_name = config_name
        self.text_fields = text_fields or ["text"]
        self.join_text_fields_with = join_text_fields_with
        self.repeat = repeat
        self.rank = rank
        self.world_size = world_size

    def _iter_documents(self) -> Iterator[str]:
        while True:
            dataset = load_dataset(
                self.repo_id,
                self.config_name,
                split=self.split,
                streaming=True,
            )
            dataset = dataset.shard(num_shards=self.world_size, index=self.rank)
            seen_any = False
            for row in dataset:
                text = render_text(row, self.text_fields, self.join_text_fields_with)
                if text:
                    seen_any = True
                    yield text
            if not self.repeat:
                break
            if not seen_any:
                raise RuntimeError(f"No usable rows found in {self.repo_id}:{self.split}")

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
