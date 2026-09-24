from __future__ import annotations

from modules.pe.rope import RotaryPositionalEncoding


def build_positional_encoding(pe_cfg: dict, head_dim: int, max_seq_len: int):
    pe_type = pe_cfg.get("type", "rope")
    if pe_type == "rope":
        return RotaryPositionalEncoding(head_dim=head_dim, max_seq_len=max_seq_len, base=pe_cfg.get("base", 10000.0))
    raise ValueError(
        f"Unknown positional encoding type: {pe_type!r}. "
        f"This release only ships the 'rope' encoder actually used by the "
        f"paper's runs; other PE variants (alibi, yarn, rope_scaled, "
        f"rope_turkish) were part of a separate ablation and are not "
        f"included in this release."
    )
