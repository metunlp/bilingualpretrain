from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Iterable

import torch

from utils.logging import get_logger


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LambdaLR,
        train_loader: Iterable,
        val_loader: Iterable | None,
        config: dict,
        save_dir: str,
        device: torch.device,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.logger = get_logger("trainer", rank=rank)

        training_cfg = config["training"]
        self.max_steps = int(training_cfg["max_steps"])
        self.grad_accum_steps = int(training_cfg.get("grad_accum_steps", 1))
        self.clip_grad_norm = float(training_cfg.get("clip_grad_norm", 1.0))
        self.log_interval = int(training_cfg.get("log_interval", 10))
        self.eval_interval = int(training_cfg.get("eval_interval", 100))
        self.eval_batches = int(training_cfg.get("eval_batches", 20))
        self.save_interval = int(training_cfg.get("save_interval", self.eval_interval))
        keep_last = training_cfg.get("keep_last")
        self.keep_last = int(keep_last) if keep_last is not None else None
        self.dtype_name = training_cfg.get("precision", "fp32").lower()
        self.use_amp = self.dtype_name in {"fp16", "bf16"} and device.type == "cuda"
        self.amp_dtype = torch.float16 if self.dtype_name == "fp16" else torch.bfloat16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and self.amp_dtype == torch.float16)
        self.step = 0
        self.last_saved_step = -1
        self.history_path = self.save_dir / "history.jsonl"

    def _autocast(self):
        if self.use_amp:
            return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)
        return contextlib.nullcontext()

    def _write_event(self, event: dict) -> None:
        if self.rank != 0:
            return
        row = dict(event)
        row["step"] = int(self.step)
        with self.history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    def save_checkpoint(self) -> None:
        if self.rank != 0:
            return
        model_to_save = self.model.module if hasattr(self.model, "module") else self.model
        path = self.save_dir / f"step_{self.step:06d}.pt"
        torch.save(
            {
                "model": model_to_save.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict(),
                "step": self.step,
                "config": self.config,
            },
            path,
        )
        self.last_saved_step = self.step
        self.logger.info("saved checkpoint: %s", path)
        if self.keep_last is not None:
            self._prune_old_checkpoints()

    def _prune_old_checkpoints(self) -> None:
        checkpoints = sorted(
            self.save_dir.glob("step_*.pt"),
            key=lambda p: int(p.stem.split("_")[1]),
        )
        for old in checkpoints[: -self.keep_last]:
            old.unlink()
            self.logger.info("pruned old checkpoint: %s", old)

    def load_checkpoint(self, checkpoint_path: str) -> None:
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        model_to_load = self.model.module if hasattr(self.model, "module") else self.model
        model_to_load.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        scaler_state = ckpt.get("scaler")
        if scaler_state:
            self.scaler.load_state_dict(scaler_state)
        self.step = int(ckpt.get("step", 0))
        self.logger.info("loaded checkpoint: %s", checkpoint_path)

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        if self.val_loader is None:
            return {}
        self.model.eval()
        losses = []
        ce_losses = []
        aux_losses = []

        for batch_idx, batch in enumerate(self.val_loader):
            if batch_idx >= self.eval_batches:
                break
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            targets = batch["targets"].to(self.device, non_blocking=True)
            word_ids = batch.get("word_ids")
            if word_ids is not None:
                word_ids = word_ids.to(self.device, non_blocking=True)
            with self._autocast():
                output = self.model(input_ids=input_ids, targets=targets, word_ids=word_ids)
            losses.append(float(output.loss.detach().cpu()))
            ce_losses.append(float(output.ce_loss.detach().cpu()))
            aux_losses.append(float(output.aux_loss.detach().cpu()))

        self.model.train()
        mean_loss = sum(losses) / max(1, len(losses))
        mean_ce = sum(ce_losses) / max(1, len(ce_losses))
        mean_aux = sum(aux_losses) / max(1, len(aux_losses))
        return {
            "val_loss": mean_loss,
            "val_ppl": math.exp(min(mean_ce, 20)),
            "val_ce_loss": mean_ce,
            "val_aux_loss": mean_aux,
        }

    def train(self) -> None:
        self.model.train()
        train_iter = iter(self.train_loader)

        while self.step < self.max_steps:
            self.optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            total_ce = 0.0
            total_aux = 0.0

            for _ in range(self.grad_accum_steps):
                try:
                    batch = next(train_iter)
                except StopIteration:
                    train_iter = iter(self.train_loader)
                    batch = next(train_iter)
                input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                targets = batch["targets"].to(self.device, non_blocking=True)
                word_ids = batch.get("word_ids")
                if word_ids is not None:
                    word_ids = word_ids.to(self.device, non_blocking=True)

                with self._autocast():
                    output = self.model(input_ids=input_ids, targets=targets, word_ids=word_ids)
                    loss = output.loss / self.grad_accum_steps

                total_loss += float(output.loss.detach().cpu())
                total_ce += float(output.ce_loss.detach().cpu())
                total_aux += float(output.aux_loss.detach().cpu())

                if self.scaler.is_enabled():
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

            if self.scaler.is_enabled():
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)

            if self.scaler.is_enabled():
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.scheduler.step()
            self.step += 1

            if self.step % self.log_interval == 0 and self.rank == 0:
                avg_loss = total_loss / self.grad_accum_steps
                avg_ce = total_ce / self.grad_accum_steps
                avg_aux = total_aux / self.grad_accum_steps
                current_lr = self.scheduler.get_last_lr()[0]
                self.logger.info(
                    "step=%d loss=%.4f ce=%.4f aux=%.4f ppl=%.2f lr=%.6e",
                    self.step,
                    avg_loss,
                    avg_ce,
                    avg_aux,
                    math.exp(min(avg_ce, 20)),
                    current_lr,
                )
                self._write_event(
                    {
                        "event": "train",
                        "loss": avg_loss,
                        "ce_loss": avg_ce,
                        "aux_loss": avg_aux,
                        "ppl": math.exp(min(avg_ce, 20)),
                        "lr": current_lr,
                    }
                )

            if self.val_loader is not None and self.step % self.eval_interval == 0:
                metrics = self.evaluate()
                if self.rank == 0 and metrics:
                    self.logger.info(
                        "eval step=%d val_loss=%.4f val_ce=%.4f val_aux=%.4f val_ppl=%.2f",
                        self.step,
                        metrics["val_loss"],
                        metrics["val_ce_loss"],
                        metrics["val_aux_loss"],
                        metrics["val_ppl"],
                    )
                    self._write_event(
                        {
                            "event": "eval",
                            "loss": metrics["val_loss"],
                            "ce_loss": metrics["val_ce_loss"],
                            "aux_loss": metrics["val_aux_loss"],
                            "ppl": metrics["val_ppl"],
                            "lr": self.scheduler.get_last_lr()[0],
                        }
                    )

            if self.step % self.save_interval == 0:
                self.save_checkpoint()

        if self.last_saved_step != self.step:
            self.save_checkpoint()
