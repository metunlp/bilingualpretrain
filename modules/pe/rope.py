from __future__ import annotations

import torch
from torch import nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


class PositionalEncoding(nn.Module):
    def effective_positions(self, positions: torch.Tensor, word_ids: torch.Tensor | None = None) -> torch.Tensor:
        if word_ids is None:
            return positions.float()
        return word_ids.float()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
        word_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return q, k


class RotaryPositionalEncoding(PositionalEncoding):
    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE head_dim must be even")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _build_cos_sin(self, positions: torch.Tensor, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq.to(device=device)
        freqs = positions.float().to(device=device).unsqueeze(-1) * inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        if emb.dim() == 2:
            cos = emb.cos().to(dtype=dtype)[None, None, :, :]
            sin = emb.sin().to(dtype=dtype)[None, None, :, :]
        else:
            cos = emb.cos().to(dtype=dtype)[:, None, :, :]
            sin = emb.sin().to(dtype=dtype)[:, None, :, :]
        return cos, sin

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
        word_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        effective_positions = self.effective_positions(positions, word_ids=word_ids)
        cos, sin = self._build_cos_sin(effective_positions, q.device, q.dtype)
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        return q, k
