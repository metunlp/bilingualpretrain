from __future__ import annotations

import torch
from torch.utils.data import Dataset

PROMPT_WITH_INPUT = (
    "Aşağıda, daha geniş bir bağlam sağlayan bir girdiyle birlikte bir görevi "
    "açıklayan talimat bulunmaktadır. Talimatı yeterince sağlayan bir çıktı yaz.\n"
    "### Talimat:\n{instruction}\n### Girdi:\n{input}\n### Çıktı:\n"
)
PROMPT_NO_INPUT = (
    "Aşağıda bir görevi açıklayan talimat bulunmaktadır. Talimatı yeterince "
    "sağlayan bir çıktı yaz.\n### Talimat:\n{instruction}\n### Çıktı:\n"
)


def build_prompt(instruction: str, input_text: str) -> str:
    if input_text:
        return PROMPT_WITH_INPUT.format(instruction=instruction, input=input_text)
    return PROMPT_NO_INPUT.format(instruction=instruction)


class InstructionDataset(Dataset):
    """Map-style Alpaca-format (instruction/input/output) dataset.

    Loss is masked to the output span: targets covering the prompt are set to
    -100 (``F.cross_entropy``'s default ``ignore_index``), so training only
    optimizes for producing the completion, not for reproducing the prompt.
    """

    def __init__(self, hf_repo_id: str, tokenizer, max_seq_len: int, split: str = "train") -> None:
        from datasets import load_dataset

        self.tokenizer = tokenizer
        self.raw_tokenizer = tokenizer.tokenizer  # underlying HF AutoTokenizer (HFTokenizerWrapper)
        self.max_seq_len = max_seq_len
        self.add_bos = getattr(tokenizer, "add_bos", True)
        self.examples = load_dataset(hf_repo_id, split=split)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        row = self.examples[idx]
        instruction = row.get("instruction") or ""
        input_text = row.get("input") or ""
        output = row.get("output") or ""

        prompt = build_prompt(instruction, input_text)
        prompt_ids = self.raw_tokenizer.encode(prompt, add_special_tokens=False)
        output_ids = self.raw_tokenizer.encode(output, add_special_tokens=False)

        bos = [self.tokenizer.bos_token_id] if self.add_bos else []
        full_ids = bos + prompt_ids + output_ids + [self.tokenizer.eos_token_id]
        full_ids = full_ids[: self.max_seq_len + 1]

        input_ids = torch.tensor(full_ids[:-1], dtype=torch.long)
        targets = torch.tensor(full_ids[1:], dtype=torch.long)

        # targets[i] predicts full_ids[i + 1]; mask every position whose
        # target token still belongs to the prompt span (BOS + instruction +
        # input), so only the output (+ EOS) contributes to the loss.
        prompt_len = len(bos) + len(prompt_ids)
        mask_upto = min(prompt_len - 1, targets.size(0))
        if mask_upto > 0:
            targets[:mask_upto] = -100

        return {"input_ids": input_ids, "targets": targets}


def instruction_collate_fn(batch: list[dict], pad_token_id: int) -> dict:
    max_len = max(item["input_ids"].size(0) for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    targets = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        n = item["input_ids"].size(0)
        input_ids[i, :n] = item["input_ids"]
        targets[i, :n] = item["targets"]
    return {"input_ids": input_ids, "targets": targets}
