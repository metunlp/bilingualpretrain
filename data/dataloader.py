from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, DistributedSampler

from data.binary_dataset import BinaryDataset, MultiBinaryDataset
from data.dataset import TextChunkDataset
from data.hf_dataset import HuggingFaceTextDataset
from data.hf_stream import HuggingFaceStreamingDataset
from data.instruction_dataset import InstructionDataset, instruction_collate_fn
from data.mixed_source import MixedSourceDataset
from data.wiki_oscar import WikiOscarParquetDataset


def build_dataloader(
    data_dir: str,
    tokenizer,
    seq_len: int,
    batch_size: int,
    num_workers: int = 0,
    dataset_type: str = "auto",
    text_column: str = "text",
    parquet_batch_size: int = 1024,
    repeat: bool = True,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 42,
    sources: list[dict] | None = None,
    hf_repo_id: str | None = None,
    hf_config_name: str | None = None,
    hf_split: str = "train",
    text_fields: list[str] | None = None,
):
    if dataset_type == "binary":
        dataset = BinaryDataset(
            data_dir=data_dir,
            seq_len=seq_len,
            repeat=repeat,
            rank=rank,
            world_size=world_size,
        )
    elif dataset_type == "binary_mix":
        if sources:
            dataset = MultiBinaryDataset(
                sources=sources,
                seq_len=seq_len,
                seed=seed,
                rank=rank,
                world_size=world_size,
            )
        else:
            # val loader gibi tek kaynaklı durumlarda binary'e düş
            dataset = BinaryDataset(
                data_dir=data_dir,
                seq_len=seq_len,
                repeat=repeat,
                rank=rank,
                world_size=world_size,
            )
    elif dataset_type == "mixed":
        if not sources:
            raise ValueError("dataset_type=mixed requires data.sources")
        dataset = MixedSourceDataset(
            sources=sources,
            tokenizer=tokenizer,
            seq_len=seq_len,
            repeat=repeat,
            rank=rank,
            world_size=world_size,
            seed=seed,
        )
    elif dataset_type == "hf_stream":
        if not hf_repo_id:
            raise ValueError("dataset_type=hf_stream requires data.hf_repo_id")
        dataset = HuggingFaceStreamingDataset(
            repo_id=hf_repo_id,
            config_name=hf_config_name,
            split=hf_split,
            tokenizer=tokenizer,
            seq_len=seq_len,
            text_fields=text_fields or [text_column],
            repeat=repeat,
            rank=rank,
            world_size=world_size,
        )
    elif dataset_type == "wiki_oscar":
        dataset = WikiOscarParquetDataset(
            data_dir=data_dir,
            tokenizer=tokenizer,
            seq_len=seq_len,
            text_column=text_column,
            parquet_batch_size=parquet_batch_size,
            repeat=repeat,
            rank=rank,
            world_size=world_size,
        )
    elif dataset_type == "text":
        dataset = TextChunkDataset(
            data_dir=data_dir,
            tokenizer=tokenizer,
            seq_len=seq_len,
            repeat=repeat,
            rank=rank,
            world_size=world_size,
        )
    elif dataset_type == "auto":
        has_parquet = any(p.suffix == ".parquet" for p in Path(data_dir).rglob("*"))
        if has_parquet:
            dataset = WikiOscarParquetDataset(
                data_dir=data_dir,
                tokenizer=tokenizer,
                seq_len=seq_len,
                text_column=text_column,
                parquet_batch_size=parquet_batch_size,
                repeat=repeat,
                rank=rank,
                world_size=world_size,
            )
        else:
            dataset = TextChunkDataset(
                data_dir=data_dir,
                tokenizer=tokenizer,
                seq_len=seq_len,
                repeat=repeat,
                rank=rank,
                world_size=world_size,
            )
    else:
        raise ValueError(f"Unknown dataset_type: {dataset_type}")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def build_hf_dataloader(
    dataset_name: str,
    split: str,
    tokenizer,
    seq_len: int,
    batch_size: int,
    num_workers: int = 0,
    text_column: str = "text",
    skip: int = 0,
    max_samples: int | None = None,
    repeat: bool = True,
    rank: int = 0,
    world_size: int = 1,
):
    dataset = HuggingFaceTextDataset(
        dataset_name=dataset_name,
        split=split,
        tokenizer=tokenizer,
        seq_len=seq_len,
        text_column=text_column,
        skip=skip,
        max_samples=max_samples,
        repeat=repeat,
        rank=rank,
        world_size=world_size,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def build_instruction_dataloader(
    hf_repo_id: str,
    tokenizer,
    seq_len: int,
    batch_size: int,
    num_workers: int = 0,
    split: str = "train",
    rank: int = 0,
    world_size: int = 1,
):
    dataset = InstructionDataset(
        hf_repo_id=hf_repo_id,
        tokenizer=tokenizer,
        max_seq_len=seq_len,
        split=split,
    )
    sampler = None
    if world_size > 1:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=lambda batch: instruction_collate_fn(batch, tokenizer.pad_token_id),
    )
