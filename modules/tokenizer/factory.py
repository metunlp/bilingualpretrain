from __future__ import annotations

from modules.tokenizer.tokenizer_wrapper import TokenizerWrapper


def build_tokenizer(config: dict) -> TokenizerWrapper:
    tokenizer_cfg = config.get("tokenizer", {}) or {}
    tokenizer_type = tokenizer_cfg.get("type", "hf_pretrained")

    if tokenizer_type in {"byte_level_bpe", "hf", "hf_pretrained"}:
        from modules.tokenizer.hf_tokenizer_wrapper import HFTokenizerWrapper

        return HFTokenizerWrapper(
            pretrained_name_or_path=tokenizer_cfg.get("pretrained_name_or_path"),
            tokenizer_path=tokenizer_cfg.get("tokenizer_path"),
            pad_token_id=tokenizer_cfg.get("pad_token_id"),
            bos_token_id=tokenizer_cfg.get("bos_token_id"),
            eos_token_id=tokenizer_cfg.get("eos_token_id"),
            add_bos=bool(tokenizer_cfg.get("add_bos", False)),
            add_eos=bool(tokenizer_cfg.get("add_eos", True)),
            use_fast=bool(tokenizer_cfg.get("use_fast", True)),
            trust_remote_code=bool(tokenizer_cfg.get("trust_remote_code", False)),
        )

    raise ValueError(f"Unknown tokenizer type: {tokenizer_type}")
