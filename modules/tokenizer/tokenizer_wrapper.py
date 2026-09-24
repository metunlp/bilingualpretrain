from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TokenizerWrapper:
    vocab_size: int
    pad_token_id: int
    bos_token_id: int
    eos_token_id: int

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def encode_with_metadata(self, text: str) -> dict[str, list[int]]:
        return {"input_ids": self.encode(text)}

    def word_ids_from_token_ids(self, token_ids: list[int]) -> list[int] | None:
        return None

    def decode(self, tokens: list[int]) -> str:
        raise NotImplementedError
