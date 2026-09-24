from __future__ import annotations


def encode_document(tokenizer, text: str, next_word_offset: int) -> tuple[list[int], list[int] | None, int]:
    encoded = tokenizer.encode_with_metadata(text)
    token_ids = list(encoded["input_ids"])
    word_ids = encoded.get("word_ids")
    if word_ids is None:
        return token_ids, None, next_word_offset
    adjusted = [int(word_id) + next_word_offset for word_id in word_ids]
    updated_offset = adjusted[-1] + 1 if adjusted else next_word_offset
    return token_ids, adjusted, updated_offset
