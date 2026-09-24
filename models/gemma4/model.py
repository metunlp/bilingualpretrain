"""Gemma 4 (31B reference) dense decoder-only transformer.

Port of the Gemma 4 architecture as described by the public architecture
diagram, adapted to this repository's training infrastructure. The main
architectural features that distinguish this model from the baseline
``core.model.DecoderOnlyTransformer`` are:

  * **Sandwich RMSNorm**: each sublayer (attention and MLP) is wrapped by a
    pre-norm *and* a post-norm. That is,

        x = x + PostNorm( Attn( PreNorm(x) ) )
        x = x + PostNorm( MLP ( PreNorm(x) ) )

    This differs from LLaMA/gpt-oss which use pre-norm only.
  * **QK-Norm**: a per-head RMSNorm is applied to Q and K (on the ``head_dim``
    axis) before the positional encoding rotation. Stabilises large-model
    training — see Gemma 2 / Gemma 3 tech reports.
  * **Alternating local/global attention (5:1 ratio)**: five sliding-window
    (banded causal) layers followed by one full-context (dense causal) layer,
    repeated. Local and global layers use *different* numbers of KV heads
    (Gemma 4 31B: 16 local / 4 global).
  * **Grouped-Query Attention**: ``num_attention_heads`` Q heads mapped onto a
    smaller number of KV heads. Layer-type-dependent, see above.
  * **GeGLU feed-forward**: ``down( gelu(gate(x), approximate='tanh') * up(x) )``.
    Note the activation is GELU, not SiLU as in LLaMA's SwiGLU.
  * **Embedding scaling**: token embeddings are multiplied by
    ``sqrt(hidden_size)`` before entering the stack, matching the Gemma
    reference implementation.
  * **Untied LM head** by default (the 31B config uses a separate output
    projection).

Positional encoding is pluggable via the ``pe`` config section. Any encoder
registered in ``modules.pe.registry`` (RoPE, YaRN, ALiBi, Turkish-aware
variants, etc.) can be used.

Adaptations for this repository:

  * Parameters are created in the default dtype (fp32). Mixed precision is
    handled by ``torch.autocast`` inside the existing ``Trainer``.
  * Forward returns a :class:`core.model.ModelOutput` (with a zero ``aux_loss``
    since this is a dense model) so the trainer, evaluator and generation
    utilities use it unchanged.
  * Weight initialisation is ``N(0, 0.02)``; the reference assumes checkpoint
    loading from a pretrained model.
  * The attention implementation uses PyTorch SDPA. For local layers a 2D
    banded-causal mask is built on the fly; global layers use the built-in
    ``is_causal=True`` fast path.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from models.output import ModelOutput
from modules.pe.registry import build_positional_encoding


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class Gemma4Config:
    """Structural hyperparameters for the Gemma 4 architecture.

    Defaults mirror the Gemma 4 31B reference configuration. All fields are
    overridable through the ``model`` section of the YAML config.
    """

    # Depth / width
    num_hidden_layers: int = 60
    hidden_size: int = 5376
    intermediate_size: int = 21504
    vocab_size: int = 262_000  # overridden by tokenizer at runtime

    # Attention — Q head count is shared across layer types; KV head count
    # is layer-type dependent.
    num_attention_heads: int = 32
    num_kv_heads_local: int = 16
    num_kv_heads_global: int = 4
    head_dim: int | None = None  # defaults to hidden_size / num_attention_heads

    # Local/global attention scheduling
    sliding_window: int = 4096
    # ``local_global_ratio`` local layers followed by 1 global layer, repeated.
    # The 31B diagram shows a 5:1 local:global ratio.
    local_global_ratio: int = 5

    # Normalization
    norm_eps: float = 1e-6
    qk_norm: bool = True

    # Sequence length
    max_seq_len: int = 8192

    # Regularisation / head tying
    dropout: float = 0.0
    tie_embeddings: bool = False

    # Embedding scaling (Gemma reference: multiply by sqrt(hidden_size))
    embedding_scale: bool = True


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


class Gemma4RMSNorm(nn.Module):
    """RMSNorm computed in float32 for numerical stability.

    Used both for the sublayer sandwich norms (on ``hidden_size``) and for
    the QK-Norm applied on the per-head ``head_dim`` axis.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms * self.weight.float()).to(dtype)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def _repeat_kv(x: torch.Tensor, repeats: int) -> torch.Tensor:
    if repeats == 1:
        return x
    bsz, kv_heads, seq, dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, kv_heads, repeats, seq, dim)
        .reshape(bsz, kv_heads * repeats, seq, dim)
    )


class Gemma4Attention(nn.Module):
    """Grouped-Query Attention with QK-Norm and optional sliding window.

    The KV head count depends on whether this instance is part of a *local*
    (sliding window) or *global* (full context) layer, as determined by
    :class:`Gemma4DecoderLayer`.

    Positional encoding is injected from the config-driven PE registry,
    supporting RoPE, YaRN, ALiBi, Turkish-aware variants, etc.
    """

    def __init__(
        self,
        cfg: Gemma4Config,
        is_global: bool,
        positional_encoding: nn.Module,
    ) -> None:
        super().__init__()
        self.is_global = is_global
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = (
            cfg.num_kv_heads_global if is_global
            else cfg.num_kv_heads_local
        )
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_kv_heads "
                f"(got {self.num_heads} / {self.num_kv_heads})"
            )
        self.head_dim = cfg.head_dim or (
            cfg.hidden_size // cfg.num_attention_heads
        )
        self.sliding_window: int | None = (
            None if is_global else cfg.sliding_window
        )
        self.dropout_p = cfg.dropout

        self.q_proj = nn.Linear(
            cfg.hidden_size, self.num_heads * self.head_dim, bias=False,
        )
        self.k_proj = nn.Linear(
            cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False,
        )
        self.v_proj = nn.Linear(
            cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, cfg.hidden_size, bias=False,
        )

        if cfg.qk_norm:
            self.q_norm = Gemma4RMSNorm(self.head_dim, eps=cfg.norm_eps)
            self.k_norm = Gemma4RMSNorm(self.head_dim, eps=cfg.norm_eps)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

        self.pe = positional_encoding

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        word_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(
            bsz, seq_len, self.num_heads, self.head_dim,
        ).transpose(1, 2)
        k = self.k_proj(x).view(
            bsz, seq_len, self.num_kv_heads, self.head_dim,
        ).transpose(1, 2)
        v = self.v_proj(x).view(
            bsz, seq_len, self.num_kv_heads, self.head_dim,
        ).transpose(1, 2)

        # QK-Norm is applied on the per-head feature axis before PE.
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Apply positional encoding (q/k are already B, H, T, D).
        q, k = self.pe(q, k, positions, word_ids=word_ids)

        # Expand KV heads to match Q heads for SDPA.
        repeats = self.num_heads // self.num_kv_heads
        k = _repeat_kv(k, repeats)
        v = _repeat_kv(v, repeats)

        # Compute attention bias from PE (for ALiBi-family encodings).
        attn_bias = None
        if hasattr(self.pe, "attention_bias"):
            attn_bias = self.pe.attention_bias(
                num_heads=self.num_heads,
                seq_len=seq_len,
                device=x.device,
                dtype=q.dtype,
                positions=positions,
                word_ids=word_ids,
            )

        dropout_p = self.dropout_p if self.training else 0.0

        if attn_bias is not None:
            # Build a combined causal + PE-bias mask.
            causal = torch.ones(
                seq_len, seq_len, device=x.device, dtype=torch.bool,
            ).tril()
            attn_mask = attn_bias.masked_fill(~causal, float("-inf"))
            if (self.sliding_window is not None
                    and seq_len > self.sliding_window):
                idx = torch.arange(seq_len, device=x.device)
                banded = idx[:, None] - idx[None, :] < self.sliding_window
                attn_mask = attn_mask.masked_fill(~banded, float("-inf"))
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                is_causal=False,
                dropout_p=dropout_p,
            )
        elif (self.sliding_window is not None
              and seq_len > self.sliding_window):
            # Banded causal mask for sliding-window layers.
            idx = torch.arange(seq_len, device=x.device)
            causal = idx[:, None] >= idx[None, :]
            banded = idx[:, None] - idx[None, :] < self.sliding_window
            keep = causal & banded
            attn_mask = torch.zeros(
                seq_len, seq_len, device=x.device, dtype=q.dtype,
            )
            attn_mask = attn_mask.masked_fill(~keep, float("-inf"))
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                is_causal=False,
                dropout_p=dropout_p,
            )
        else:
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                is_causal=True,
                dropout_p=dropout_p,
            )

        y = y.transpose(1, 2).contiguous().view(
            bsz, seq_len, self.num_heads * self.head_dim,
        )
        return self.o_proj(y)


# ---------------------------------------------------------------------------
# Feed-forward (GeGLU)
# ---------------------------------------------------------------------------


class Gemma4MLP(nn.Module):
    """Gated feed-forward block with GELU activation (GeGLU).

    Matches the diagram: ``Linear → GELU`` in parallel with ``Linear`` is
    elementwise-multiplied, then projected back down. Gemma uses the
    tanh-approximate GELU that matches the JAX reference.
    """

    def __init__(self, cfg: Gemma4Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(
            cfg.hidden_size, cfg.intermediate_size, bias=False,
        )
        self.up_proj = nn.Linear(
            cfg.hidden_size, cfg.intermediate_size, bias=False,
        )
        self.down_proj = nn.Linear(
            cfg.intermediate_size, cfg.hidden_size, bias=False,
        )
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.gelu(self.gate_proj(x), approximate="tanh")
        up = self.up_proj(x)
        return self.dropout(self.down_proj(gate * up))


# ---------------------------------------------------------------------------
# Decoder layer (sandwich norm)
# ---------------------------------------------------------------------------


def _layer_is_global(layer_idx: int, ratio: int) -> bool:
    """Every ``(ratio + 1)``-th layer (1-indexed) is global.

    For the default ratio=5 this gives layers 5, 11, 17, ... (0-indexed)
    as the global/full-attention layers.
    """
    return ((layer_idx + 1) % (ratio + 1)) == 0


class Gemma4DecoderLayer(nn.Module):
    def __init__(
        self,
        cfg: Gemma4Config,
        layer_idx: int,
        positional_encoding: nn.Module,
    ) -> None:
        super().__init__()
        self.is_global = _layer_is_global(
            layer_idx, cfg.local_global_ratio,
        )
        self.attn = Gemma4Attention(
            cfg, is_global=self.is_global,
            positional_encoding=positional_encoding,
        )
        self.mlp = Gemma4MLP(cfg)

        self.pre_attn_norm = Gemma4RMSNorm(
            cfg.hidden_size, eps=cfg.norm_eps,
        )
        self.post_attn_norm = Gemma4RMSNorm(
            cfg.hidden_size, eps=cfg.norm_eps,
        )
        self.pre_mlp_norm = Gemma4RMSNorm(
            cfg.hidden_size, eps=cfg.norm_eps,
        )
        self.post_mlp_norm = Gemma4RMSNorm(
            cfg.hidden_size, eps=cfg.norm_eps,
        )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        word_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Attention sandwich.
        h = self.pre_attn_norm(x)
        h = self.attn(h, positions, word_ids=word_ids)
        h = self.post_attn_norm(h)
        x = x + h

        # MLP sandwich.
        h = self.pre_mlp_norm(x)
        h = self.mlp(h)
        h = self.post_mlp_norm(h)
        x = x + h
        return x


# ---------------------------------------------------------------------------
# Transformer stack
# ---------------------------------------------------------------------------


class Gemma4Transformer(nn.Module):
    def __init__(
        self, cfg: Gemma4Config, positional_encoding: nn.Module,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([
            Gemma4DecoderLayer(cfg, i, positional_encoding)
            for i in range(cfg.num_hidden_layers)
        ])
        self.final_norm = Gemma4RMSNorm(
            cfg.hidden_size, eps=cfg.norm_eps,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        word_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device)
        x = self.embed_tokens(input_ids)
        if self.cfg.embedding_scale:
            x = x * (self.cfg.hidden_size ** 0.5)
        for layer in self.layers:
            x = layer(x, positions, word_ids=word_ids)
        return self.final_norm(x)


# ---------------------------------------------------------------------------
# Causal-LM wrapper (returned by the builder)
# ---------------------------------------------------------------------------


class Gemma4ForCausalLM(nn.Module):
    """Gemma4 transformer + LM head, exposing the repo's ``ModelOutput``
    API."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        model_cfg = config["model"]
        pe_cfg = config.get("pe", {})
        field_names = set(Gemma4Config.__dataclass_fields__.keys())
        cfg_kwargs = {
            k: v for k, v in model_cfg.items() if k in field_names
        }
        self.cfg = Gemma4Config(**cfg_kwargs)
        if self.cfg.head_dim is None:
            self.cfg.head_dim = (
                self.cfg.hidden_size // self.cfg.num_attention_heads
            )

        positional_encoding = build_positional_encoding(
            pe_cfg=pe_cfg,
            head_dim=self.cfg.head_dim,
            max_seq_len=self.cfg.max_seq_len,
        )

        self.transformer = Gemma4Transformer(
            self.cfg, positional_encoding,
        )
        if self.cfg.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(
                self.cfg.hidden_size, self.cfg.vocab_size, bias=False,
            )

        self.max_seq_len = self.cfg.max_seq_len
        training_cfg = config.get("training", {})
        self.aux_loss_weight = float(
            training_cfg.get("aux_loss_weight", 0.0),
        )

        self.apply(self._init_weights)
        n = sum(p.numel() for p in self.parameters())
        print(
            f"Initialized Gemma4 with {n:,} parameters ({n / 1e6:.2f}M)",
        )

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        word_ids: torch.Tensor | None = None,
    ) -> ModelOutput:
        _, seq_len = input_ids.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"max_seq_len={self.max_seq_len}"
            )

        h = self.transformer(input_ids, word_ids=word_ids)
        if self.lm_head is None:
            logits = h @ self.transformer.embed_tokens.weight.t()
        else:
            logits = self.lm_head(h)

        aux_loss = h.new_zeros(())  # dense model: no routing loss
        ce_loss: torch.Tensor | None = None
        loss: torch.Tensor | None = None
        if targets is not None:
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
            loss = ce_loss
        return ModelOutput(
            logits=logits, loss=loss,
            ce_loss=ce_loss, aux_loss=aux_loss,
        )
