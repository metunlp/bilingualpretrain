"""
Tokenizes a HuggingFace dataset to uint32 binary .bin files.

Usage examples:

  # Turkish FineWeb filtered
  python experiments/tokenize_dataset.py \
    --dataset elifozgeyilmaz/turkish-fineweb-filtered \
    --text-column text \
    --target-tokens 20_000_000_000 \
    --output-dir /data/tokens/turkish_fineweb

  # Turkish HPLT filtered
  python experiments/tokenize_dataset.py \
    --dataset elifozgeyilmaz/turkish-hplt2-filtered \
    --text-column text \
    --target-tokens 23_000_000_000 \
    --output-dir /data/tokens/turkish_hplt

  # Azerbaijani (FineWeb-2)
  python experiments/tokenize_dataset.py \
    --dataset HuggingFaceFW/fineweb-2 \
    --subset azj_Latn \
    --text-column text \
    --target-tokens 9_600_000_000 \
    --output-dir /data/tokens/azerbaijani

  # French (FineWeb-2)
  python experiments/tokenize_dataset.py \
    --dataset HuggingFaceFW/fineweb-2 \
    --subset fra_Latn \
    --text-column text \
    --target-tokens 9_600_000_000 \
    --output-dir /data/tokens/french

  # English (FineWeb v1)
  python experiments/tokenize_dataset.py \
    --dataset HuggingFaceFW/fineweb \
    --subset CC-MAIN-2025-26 \
    --text-column text \
    --target-tokens 9_600_000_000 \
    --output-dir /data/tokens/english

  # Finnish (FineWeb-2)
  python experiments/tokenize_dataset.py \
    --dataset HuggingFaceFW/fineweb-2 \
    --subset fin_Latn \
    --text-column text \
    --target-tokens 9_600_000_000 \
    --output-dir /data/tokens/finnish

  # Turkish mC4 (extra ~7B to fill run1)
  python experiments/tokenize_dataset.py \
    --dataset allenai/c4 \
    --subset tr \
    --text-column text \
    --target-tokens 7_000_000_000 \
    --output-dir /data/tokens/turkish_mc4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

GEMMA_MODEL_ID = "google/gemma-4-E2B-it"
TOKENS_PER_FILE = 250_000_000  # 250M token per file = ~1GB


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="HuggingFace dataset name")
    parser.add_argument("--subset", default=None, help="Dataset subset/config name")
    parser.add_argument("--split", default="train", help="Dataset split (default: train)")
    parser.add_argument("--text-column", default="text", help="Column containing text")
    parser.add_argument("--target-tokens", type=int, required=True,
                        help="Stop after this many tokens")
    parser.add_argument("--output-dir", required=True, help="Output directory for .bin files")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer: {GEMMA_MODEL_ID}")
    tokenizer = Tokenizer.from_pretrained(GEMMA_MODEL_ID)

    print(f"Loading dataset: {args.dataset}" + (f" [{args.subset}]" if args.subset else ""))
    ds = load_dataset(
        args.dataset,
        name=args.subset,
        split=args.split,
        streaming=True,
    )

    total_tokens = 0
    file_idx = 0
    buffer = []
    doc_count = 0
    start_time = time.time()

    def flush_buffer(buf: list[int], idx: int) -> Path:
        path = output_dir / f"shard_{idx:05d}.bin"
        arr = np.array(buf, dtype=np.uint32)
        arr.tofile(path)
        print(f"  wrote {path} ({len(buf):,} tokens, {len(buf)*4/1e9:.2f} GB)")
        return path

    print(f"Target: {args.target_tokens:,} tokens → output: {output_dir}")
    print()

    for doc in ds:
        text = doc.get(args.text_column, "")
        if not text:
            continue

        token_ids = tokenizer.encode(text).ids
        buffer.extend(token_ids)
        total_tokens += len(token_ids)
        doc_count += 1

        # Flush when buffer reaches file size
        while len(buffer) >= TOKENS_PER_FILE:
            flush_buffer(buffer[:TOKENS_PER_FILE], file_idx)
            buffer = buffer[TOKENS_PER_FILE:]
            file_idx += 1

        # Progress every 10K docs
        if doc_count % 10_000 == 0:
            elapsed = time.time() - start_time
            speed = total_tokens / elapsed / 1e6
            pct = total_tokens / args.target_tokens * 100
            print(f"  docs={doc_count:,}  tokens={total_tokens/1e9:.2f}B"
                  f"  ({pct:.1f}%)  speed={speed:.1f}M tok/s")

        if total_tokens >= args.target_tokens:
            break

    # Flush remaining
    if buffer:
        flush_buffer(buffer, file_idx)
        file_idx += 1

    elapsed = time.time() - start_time
    print()
    print(f"Done.")
    print(f"  Total tokens : {total_tokens:,} ({total_tokens/1e9:.2f}B)")
    print(f"  Total files  : {file_idx}")
    print(f"  Total docs   : {doc_count:,}")
    print(f"  Elapsed      : {elapsed/3600:.1f}h")
    print(f"  Output dir   : {output_dir}")

    # Write metadata
    meta_path = output_dir / "meta.txt"
    with open(meta_path, "w") as f:
        f.write(f"dataset={args.dataset}\n")
        f.write(f"subset={args.subset}\n")
        f.write(f"total_tokens={total_tokens}\n")
        f.write(f"total_files={file_idx}\n")
        f.write(f"total_docs={doc_count}\n")
        f.write(f"tokenizer={GEMMA_MODEL_ID}\n")
    print(f"  Metadata     : {meta_path}")


if __name__ == "__main__":
    main()
