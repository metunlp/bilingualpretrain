from __future__ import annotations

from pathlib import Path

from transformers import AutoTokenizer

from modules.tokenizer.tokenizer_wrapper import TokenizerWrapper


class HFTokenizerWrapper(TokenizerWrapper):
    def __init__(
        self,
        pretrained_name_or_path: str | None = None,
        tokenizer_path: str | None = None,
        pad_token_id: int | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        add_bos: bool = False,
        add_eos: bool = True,
        use_fast: bool = True,
        trust_remote_code: bool = False,
    ) -> None:
        source = tokenizer_path or pretrained_name_or_path
        if source is None:
            raise ValueError("Set tokenizer.pretrained_name_or_path or tokenizer.tokenizer_path")
        if tokenizer_path is not None:
            tokenizer_file = Path(tokenizer_path)
            if not tokenizer_file.is_file():
                raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_file}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            source,
            use_fast=use_fast,
            trust_remote_code=trust_remote_code,
        )
        vocab_size = int(len(self.tokenizer))
        resolved_eos = eos_token_id if eos_token_id is not None else self.tokenizer.eos_token_id
        resolved_bos = bos_token_id if bos_token_id is not None else self.tokenizer.bos_token_id
        resolved_pad = pad_token_id if pad_token_id is not None else self.tokenizer.pad_token_id
        if resolved_eos is None:
            raise ValueError("Could not resolve eos_token_id from config or tokenizer")
        if resolved_bos is None:
            resolved_bos = resolved_eos
        if resolved_pad is None:
            resolved_pad = resolved_eos
        super().__init__(
            vocab_size=vocab_size,
            pad_token_id=int(resolved_pad),
            bos_token_id=int(resolved_bos),
            eos_token_id=int(resolved_eos),
        )
        self.add_bos = add_bos
        self.add_eos = add_eos

    def encode(self, text: str) -> list[int]:
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if self.add_bos:
            token_ids = [self.bos_token_id] + token_ids
        if self.add_eos:
            token_ids = token_ids + [self.eos_token_id]
        return token_ids

    def _build_word_ids_from_offsets(self, text: str, offsets: list[tuple[int, int]]) -> list[int]:
        word_ids: list[int] = []
        current_word = -1
        in_word = False
        char_word_ids: list[int] = []
        for ch in text:
            if ch.isspace():
                in_word = False
                char_word_ids.append(current_word)
                continue
            if not in_word:
                current_word += 1
                in_word = True
            char_word_ids.append(current_word)

        for start, end in offsets:
            if end <= start:
                word_ids.append(max(current_word, 0))
                continue
            token_word = None
            for idx in range(start, min(end, len(char_word_ids))):
                char_word = char_word_ids[idx]
                if char_word >= 0:
                    token_word = char_word
                    break
            if token_word is None:
                token_word = word_ids[-1] if word_ids else 0
            word_ids.append(token_word)
        return word_ids

    def encode_with_metadata(self, text: str) -> dict[str, list[int]]:
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        token_ids = list(encoded["input_ids"])
        word_ids = self._build_word_ids_from_offsets(text, list(encoded["offset_mapping"]))
        if self.add_bos:
            bos_word = word_ids[0] if word_ids else 0
            token_ids = [self.bos_token_id] + token_ids
            word_ids = [bos_word] + word_ids
        if self.add_eos:
            eos_word = word_ids[-1] if word_ids else 0
            token_ids = token_ids + [self.eos_token_id]
            word_ids = word_ids + [eos_word]
        return {"input_ids": token_ids, "word_ids": word_ids}

    def word_ids_from_token_ids(self, token_ids: list[int]) -> list[int] | None:
        special_ids = {self.pad_token_id, self.bos_token_id, self.eos_token_id}
        core_ids = [token_id for token_id in token_ids if token_id not in special_ids]
        if not core_ids:
            return [0 for _ in token_ids]
        text = self.tokenizer.decode(
            core_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        encoded = self.encode_with_metadata(text)
        rebuilt_ids = encoded["input_ids"]
        rebuilt_word_ids = encoded["word_ids"]

        if self.add_bos and rebuilt_ids and rebuilt_ids[0] == self.bos_token_id:
            rebuilt_ids = rebuilt_ids[1:]
            rebuilt_word_ids = rebuilt_word_ids[1:]
        if self.add_eos and rebuilt_ids and rebuilt_ids[-1] == self.eos_token_id:
            rebuilt_ids = rebuilt_ids[:-1]
            rebuilt_word_ids = rebuilt_word_ids[:-1]
        if rebuilt_ids != core_ids:
            return list(range(len(token_ids)))

        word_iter = iter(rebuilt_word_ids)
        result: list[int] = []
        last_word_id = 0
        for token_id in token_ids:
            if token_id in special_ids:
                result.append(last_word_id)
                continue
            last_word_id = next(word_iter)
            result.append(last_word_id)
        return result

    def decode(self, tokens: list[int]) -> str:
        filtered = [t for t in tokens if t not in {self.pad_token_id, self.bos_token_id, self.eos_token_id}]
        return self.tokenizer.decode(filtered, skip_special_tokens=True)
