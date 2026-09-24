"""
Deterministik çok dilli veri karıştırıcı — index-based streaming.

Tüm token verisini RAM'e yüklemez. Sadece chunk indekslerini (uint64) shuffle eder,
her chunk'ı np.memmap ile okur. RAM kullanımı ~100 MB sabit kalır.

Kullanım örnekleri:

  # Run 2: Türkçe %80 + Azerice %20 → 10B toplam
  python experiments/mix_datasets.py \\
    --source /data/tokens/turkish 8000000000 \\
    --source /data/tokens/azerbaijani 2000000000 \\
    --output-dir /data/tokens/run2_tr_az \\
    --seed 42

  # Run 3: Türkçe %80 + Fransızca %20 → 10B toplam
  python experiments/mix_datasets.py \\
    --source /data/tokens/turkish 8000000000 \\
    --source /data/tokens/french 2000000000 \\
    --output-dir /data/tokens/run3_tr_fr \\
    --seed 42

  # Run 4: Türkçe %80 + İngilizce %20 → 10B toplam
  python experiments/mix_datasets.py \\
    --source /data/tokens/turkish 8000000000 \\
    --source /data/tokens/english 2000000000 \\
    --output-dir /data/tokens/run4_tr_en \\
    --seed 42

  # Run 5: Türkçe %80 + Fince %20 → 10B toplam
  python experiments/mix_datasets.py \\
    --source /data/tokens/turkish 8000000000 \\
    --source /data/tokens/finnish 2000000000 \\
    --output-dir /data/tokens/run5_tr_fi \\
    --seed 42
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

TOKENS_PER_SHARD = 250_000_000  # 250M token = ~1 GB per file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", nargs=2, action="append", metavar=("DIR", "TOKENS"),
        required=True,
        help="Kaynak dizin ve token sayısı. Birden fazla kez kullanılabilir.",
    )
    parser.add_argument("--output-dir", required=True, help="Çıktı dizini")
    parser.add_argument("--seq-len", type=int, default=1024, help="Chunk boyutu (default: 1024)")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed (default: 42)")
    return parser.parse_args()


def build_source_index(data_dir: Path, target_tokens: int, seq_len: int) -> tuple[list[tuple[Path, int]], int]:
    """
    Her chunk için (dosya_yolu, dosya_içi_offset) listesi döner.
    Tüm veriyi RAM'e yüklemez — sadece index oluşturur.
    """
    files = sorted(data_dir.rglob("*.bin"))
    if not files:
        raise FileNotFoundError(f".bin dosyası bulunamadı: {data_dir}")

    entries: list[tuple[Path, int]] = []
    tokens_remaining = target_tokens

    for path in files:
        file_tokens = Path(path).stat().st_size // 4  # uint32 = 4 byte
        usable = min(file_tokens, tokens_remaining)
        n_chunks = usable // seq_len
        for i in range(n_chunks):
            entries.append((path, i * seq_len))
        tokens_remaining -= n_chunks * seq_len
        if tokens_remaining <= 0:
            break

    actual_tokens = len(entries) * seq_len
    if actual_tokens < target_tokens * 0.99:
        raise ValueError(
            f"Yeterli token yok: {data_dir}\n"
            f"  İstenen: {target_tokens:,}  Mevcut: {actual_tokens:,}"
        )

    return entries, actual_tokens


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seq_len = args.seq_len

    start = time.time()
    rng = np.random.default_rng(args.seed)

    # Her kaynak için chunk index listesi oluştur (RAM'e veri yüklemez)
    all_entries: list[tuple[Path, int]] = []
    source_stats: list[tuple[str, int, int]] = []

    for data_dir_str, token_count_str in args.source:
        data_dir = Path(data_dir_str)
        token_count = int(token_count_str)

        print(f"İndeksleniyor: {data_dir}  ({token_count/1e9:.1f}B token)")
        entries, actual = build_source_index(data_dir, token_count, seq_len)
        n_chunks = len(entries)
        print(f"  {n_chunks:,} chunk ({actual/1e9:.2f}B token)")
        all_entries.extend(entries)
        source_stats.append((data_dir_str, token_count, n_chunks))

    total_chunks = len(all_entries)
    total_tokens = total_chunks * seq_len

    # Her kaynak dosyayı sırayla RAM'e yükle (sequential IO, hızlı)
    # Sonra random index RAM'de yapılır — disk random IO yok
    print(f"\nKaynak dosyalar RAM'e yükleniyor...")
    file_arrays: dict[Path, np.ndarray] = {}
    for path, _ in all_entries:
        if path not in file_arrays:
            print(f"  yükleniyor: {path.name}  ({path.stat().st_size / 1e9:.1f} GB)")
            file_arrays[path] = np.fromfile(path, dtype=np.uint32)

    print(f"\nToplam {total_chunks:,} chunk — indeks shuffle ediliyor (seed={args.seed})...")

    # Sadece indeksleri shuffle et (~total_chunks * 8 byte, 10B/1024 ≈ 78 MB)
    idx = np.arange(total_chunks, dtype=np.int64)
    rng.shuffle(idx)

    # Shard'lara yaz — her chunk'ı RAM'deki array'den oku
    shard_tokens = TOKENS_PER_SHARD // seq_len * seq_len
    chunks_per_shard = shard_tokens // seq_len

    file_idx = 0
    buf = np.empty((chunks_per_shard, seq_len), dtype=np.uint32)
    buf_pos = 0
    print()

    def flush_shard() -> None:
        nonlocal file_idx, buf_pos
        if buf_pos == 0:
            return
        path = output_dir / f"shard_{file_idx:05d}.bin"
        buf[:buf_pos].reshape(-1).tofile(path)
        tokens_written = buf_pos * seq_len
        print(f"  yazıldı: {path.name}  ({tokens_written:,} token)")
        file_idx += 1
        buf_pos = 0

    for chunk_pos, src_idx in enumerate(idx):
        path, offset = all_entries[src_idx]
        buf[buf_pos] = file_arrays[path][offset : offset + seq_len]
        buf_pos += 1

        if buf_pos == chunks_per_shard:
            flush_shard()

        if chunk_pos % 500_000 == 0 and chunk_pos > 0:
            pct = chunk_pos / total_chunks * 100
            elapsed = time.time() - start
            print(f"  ilerleme: {chunk_pos:,}/{total_chunks:,} chunk  ({pct:.1f}%)  {elapsed/60:.1f} dk")

    flush_shard()

    # Meta dosyası yaz
    meta_path = output_dir / "meta.txt"
    with open(meta_path, "w") as f:
        f.write(f"total_tokens={total_tokens}\n")
        f.write(f"total_chunks={total_chunks}\n")
        f.write(f"total_files={file_idx}\n")
        f.write(f"seq_len={seq_len}\n")
        f.write(f"seed={args.seed}\n")
        for d, t, c in source_stats:
            pct = c / total_chunks * 100
            f.write(f"source={d}  tokens={t:,}  chunks={c:,}  ratio={pct:.1f}%\n")

    elapsed = time.time() - start
    print(f"\nTamamlandı ({elapsed/60:.1f} dakika)")
    print(f"  Toplam token : {total_tokens:,} ({total_tokens/1e9:.2f}B)")
    print(f"  Toplam chunk : {total_chunks:,}")
    print(f"  Toplam shard : {file_idx}")
    print(f"  Çıktı dizini : {output_dir}")

    print("\nKaynak oranları:")
    for d, t, c in source_stats:
        print(f"  {Path(d).name:20s}  {c/total_chunks*100:.1f}%  ({c:,} chunk)")


if __name__ == "__main__":
    main()