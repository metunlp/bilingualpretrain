from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.append(str(Path(__file__).resolve().parents[1]))

from models.builder import build_model
from data.dataloader import build_dataloader, build_hf_dataloader, build_instruction_dataloader
from modules.tokenizer import build_tokenizer
from training.optimizer import build_optimizer
from training.scheduler import build_scheduler
from training.trainer import Trainer
from utils.config import load_and_merge_configs
from utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", action="append", required=True, help="YAML config path; pass multiple times.")
    # --- local data (original) ---
    parser.add_argument("--train-data", default=None, help="Directory containing local training files.")
    parser.add_argument("--val-data", default=None, help="Directory containing local validation files.")
    # --- HuggingFace data (alternative) ---
    parser.add_argument("--hf-dataset", default=None,
                        help="HuggingFace dataset name, e.g. 'musabg/wikipedia-oscar-tr'.")
    parser.add_argument("--hf-max-train-samples", type=int, default=None,
                        help="Max documents for training. None = stream the full dataset.")
    parser.add_argument("--hf-max-val-samples", type=int, default=None,
                        help="Max documents for validation, taken after train samples. "
                             "None = skip validation.")
    # --- instruction-tuning data (Alpaca-format HF dataset) ---
    parser.add_argument("--instruction-data", default=None,
                        help="HF instruction-tuning dataset repo id, e.g. "
                             "metunlp/LlamaTurk-Instruction-Set. Mutually exclusive with "
                             "--train-data/--hf-dataset.")
    # --- shared ---
    parser.add_argument("--save-dir", required=True, help="Checkpoint directory.")
    parser.add_argument("--resume", default=None,
                         help="Checkpoint path to resume an interrupted run from "
                              "(restores model + optimizer + scheduler + scaler state).")
    parser.add_argument("--init-checkpoint", default=None,
                         help="Checkpoint path to initialize model weights from, e.g. for "
                              "fine-tuning a pretrained checkpoint (optimizer/scheduler start "
                              "fresh, unlike --resume).")
    args = parser.parse_args()
    data_sources = [args.train_data, args.hf_dataset, args.instruction_data]
    if sum(source is not None for source in data_sources) != 1:
        parser.error("Provide exactly one of --train-data, --hf-dataset, or --instruction-data.")
    if args.resume and args.init_checkpoint:
        parser.error("--resume and --init-checkpoint are mutually exclusive.")
    return args


def init_distributed() -> tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.distributed.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    return rank, local_rank, world_size


def main() -> None:
    args = parse_args()
    config = load_and_merge_configs(args.config)
    data_cfg = config.get("data", {})
    rank, local_rank, world_size = init_distributed()
    set_seed(int(config.get("seed", 42)), rank=rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    tokenizer = build_tokenizer(config)
    config["model"]["vocab_size"] = tokenizer.vocab_size

    if args.hf_dataset:
        # Streaming: no download needed. Val starts right after the train window.
        train_loader = build_hf_dataloader(
            dataset_name=args.hf_dataset,
            split="train",
            tokenizer=tokenizer,
            seq_len=config["model"]["max_seq_len"],
            batch_size=config["training"]["batch_size"],
            num_workers=config["training"].get("num_workers", 0),
            text_column=data_cfg.get("text_column", "text"),
            skip=0,
            max_samples=args.hf_max_train_samples,
            repeat=True,
            rank=rank,
            world_size=world_size,
        )
        val_loader = None
        if args.hf_max_val_samples:
            val_loader = build_hf_dataloader(
                dataset_name=args.hf_dataset,
                split="train",
                tokenizer=tokenizer,
                seq_len=config["model"]["max_seq_len"],
                batch_size=config["training"].get(
                    "eval_batch_size", config["training"]["batch_size"]
                ),
                num_workers=config["training"].get("num_workers", 0),
                text_column=data_cfg.get("text_column", "text"),
                skip=args.hf_max_train_samples or 0,
                max_samples=args.hf_max_val_samples,
                repeat=False,
                rank=rank,
                world_size=world_size,
            )
    elif args.instruction_data:
        # Instruction-tuning: finite Alpaca-format HF dataset, no held-out split
        # (downstream eval is done separately via run_eval.py after training).
        train_loader = build_instruction_dataloader(
            hf_repo_id=args.instruction_data,
            tokenizer=tokenizer,
            seq_len=config["model"]["max_seq_len"],
            batch_size=config["training"]["batch_size"],
            num_workers=config["training"].get("num_workers", 0),
            rank=rank,
            world_size=world_size,
        )
        val_loader = None
    else:
        # Build local-file-backed loaders.
        train_loader = build_dataloader(
            data_dir=args.train_data,
            tokenizer=tokenizer,
            seq_len=config["model"]["max_seq_len"],
            batch_size=config["training"]["batch_size"],
            num_workers=config["training"].get("num_workers", 0),
            dataset_type=data_cfg.get("dataset_type", "auto"),
            text_column=data_cfg.get("text_column", "text"),
            parquet_batch_size=int(data_cfg.get("parquet_batch_size", 1024)),
            repeat=True,
            rank=rank,
            world_size=world_size,
            seed=int(config.get("seed", 42)),
            sources=data_cfg.get("sources"),
            hf_repo_id=data_cfg.get("hf_repo_id"),
            hf_config_name=data_cfg.get("hf_config_name"),
            hf_split=data_cfg.get("hf_split", "train"),
            text_fields=data_cfg.get("text_fields"),
        )
        val_loader = None
        if args.val_data:
            val_loader = build_dataloader(
                data_dir=args.val_data,
                tokenizer=tokenizer,
                seq_len=config["model"]["max_seq_len"],
                batch_size=config["training"].get(
                    "eval_batch_size", config["training"]["batch_size"]
                ),
                num_workers=config["training"].get("num_workers", 0),
                dataset_type=data_cfg.get("dataset_type", "auto"),
                text_column=data_cfg.get("text_column", "text"),
                parquet_batch_size=int(data_cfg.get("parquet_batch_size", 1024)),
                repeat=False,
                rank=rank,
                world_size=world_size,
            )

    model = build_model(config).to(device)
    if args.init_checkpoint:
        # Fine-tuning init: load pretrained weights only, optimizer/scheduler
        # start fresh below (unlike --resume, which restores full trainer state).
        ckpt = torch.load(args.init_checkpoint, map_location=device)
        model.load_state_dict(ckpt["model"])
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        save_dir=args.save_dir,
        device=device,
        rank=rank,
        world_size=world_size,
    )
    if rank == 0:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
        with (Path(args.save_dir) / "merged_config.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
    if args.resume:
        trainer.load_checkpoint(args.resume)
    trainer.train()

    if world_size > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
