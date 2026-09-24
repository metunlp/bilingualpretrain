#!/bin/bash
# Run 4: Türkçe %80 + İngilizce %20 — 20B token
# Çalıştır: bash scripts/setup_run4.sh

set -e
cd ~/llamaturk2
mkdir -p logs /data/tokens

echo "=== Run 4: Tokenizasyon başlıyor ==="

# Validation seti (250M token Türkçe)
python3 experiments/tokenize_dataset.py \
  --dataset elifozgeyilmaz/turkish-hplt2-filtered \
  --text-column text \
  --target-tokens 250_000_000 \
  --output-dir /data/tokens/val

# Türkçe (16B token)
python3 experiments/tokenize_dataset.py \
  --dataset elifozgeyilmaz/turkish-hplt2-filtered \
  --text-column text \
  --target-tokens 16_000_000_000 \
  --output-dir /data/tokens/turkish

# İngilizce (4B token)
python3 experiments/tokenize_dataset.py \
  --dataset HuggingFaceFW/fineweb \
  --subset CC-MAIN-2025-26 \
  --text-column text \
  --target-tokens 4_000_000_000 \
  --output-dir /data/tokens/english

echo "=== Karıştırma başlıyor ==="

python3 experiments/mix_datasets.py \
  --source /data/tokens/turkish 8000000000 \
  --source /data/tokens/english 2000000000 \
  --output-dir /data/tokens/run4_tr_en \
  --seed 42

rm -rf /data/tokens/turkish /data/tokens/english

echo "=== Eğitim başlıyor ==="

tmux new-session -d -s run4
tmux send-keys -t run4 "python3 experiments/run_train.py \
  --config configs/base.yaml \
  --config configs/model_gemma4_small.yaml \
  --config configs/tokenizer_gemma4.yaml \
  --config configs/run_main.yaml \
  --train-data /data/tokens/run4_tr_en \
  --val-data /data/tokens/val \
  --save-dir checkpoints/run4_tr_en \
  2>&1 | tee logs/run4.log" ENTER

echo "=== Eğitim tmux 'run4' oturumunda başlatıldı ==="
echo "    Kontrol: tmux attach -t run4"
echo "    Log:     tail -f logs/run4.log"
