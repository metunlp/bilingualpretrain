from __future__ import annotations

from typing import Iterator

import torch
from torch.utils.data import IterableDataset


class HuggingFaceTextDataset(IterableDataset):
    """IterableDataset that streams text from a HuggingFace dataset.

    Uses streaming mode so no full download is required.  Pass ``max_samples``
    to limit how many documents are read (useful for smoke tests).  Pass
    ``skip`` to start reading from a later position (used to carve out a
    non-overlapping validation slice).

    Parameters
    ----------
    dataset_name:
        HuggingFace dataset identifier, e.g. ``"musabg/wikipedia-oscar-tr"``.
    split:
        Base split name, e.g. ``"train"``.
    tokenizer:
        Tokenizer with an ``encode(text) -> list[int]`` method.
    seq_len:
        Context window length.  Each yielded sample has ``seq_len`` tokens.
    text_column:
        Column name that contains the raw text.
    skip:
        Number of documents to skip at the start of the stream (default 0).
    max_samples:
        Maximum number of documents to read.  ``None`` means no limit.
    repeat:
        If ``True``, loop the dataset indefinitely (used for training).
    rank / world_size:
        For distributed training the dataset is sharded so each rank receives a
        disjoint slice of examples.
    """

    def __init__(
        self,
        dataset_name: str,
        split: str,
        tokenizer,
        seq_len: int,
        text_column: str = "text",
        skip: int = 0,
        max_samples: int | None = None,
        repeat: bool = True,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        super().__init__()
        try:
            from datasets import load_dataset  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "The 'datasets' package is required for HuggingFace data "
                "loading. Install it with: pip install datasets"
            ) from exc

        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.text_column = text_column
        self.repeat = repeat

        dataset = load_dataset(dataset_name, split=split, streaming=True)
        if world_size > 1:
            dataset = dataset.shard(num_shards=world_size, index=rank)
        if skip > 0:
            dataset = dataset.skip(skip)
        if max_samples is not None:
            dataset = dataset.take(max_samples)
        self.dataset = dataset

    def _iter_documents(self) -> Iterator[str]:
        while True:
            for example in self.dataset:
                text = example.get(self.text_column, "")
                if isinstance(text, str) and text:
                    yield text
            if not self.repeat:
                break

    def __iter__(self):
        buffer: list[int] = []
        for text in self._iter_documents():
            buffer.extend(self.tokenizer.encode(text))
            while len(buffer) >= self.seq_len + 1:
                window = buffer[: self.seq_len + 1]
                del buffer[: self.seq_len]
                yield {
                    "input_ids": torch.tensor(window[:-1], dtype=torch.long),
                    "targets": torch.tensor(window[1:], dtype=torch.long),
                }
