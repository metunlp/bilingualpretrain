#!/bin/bash
# Run 5: Türkçe %80 + Fince %20 — 20B token
# Çalıştır: bash scripts/setup_run5.sh

set -e
cd ~/llamaturk2
mkdir -p logs /data/tokens

echo "=== Run 5: Tokenizasyon başlıyor ==="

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

# Fince (4B token)
python3 experiments/tokenize_dataset.py \
  --dataset HuggingFaceFW/fineweb-2 \
  --subset fin_Latn \
  --text-column text \
  --target-tokens 4_000_000_000 \
  --output-dir /data/tokens/finnish

echo "=== Karıştırma başlıyor ==="

python3 experiments/mix_datasets.py \
  --source /data/tokens/turkish 8000000000 \
  --source /data/tokens/finnish 2000000000 \
  --output-dir /data/tokens/run5_tr_fi \
  --seed 42

rm -rf /data/tokens/turkish /data/tokens/finnish

echo "=== Eğitim başlıyor ==="

tmux new-session -d -s run5
tmux send-keys -t run5 "python3 experiments/run_train.py \
  --config configs/base.yaml \
  --config configs/model_gemma4_small.yaml \
  --config configs/tokenizer_gemma4.yaml \
  --config configs/run_main.yaml \
  --train-data /data/tokens/run5_tr_fi \
  --val-data /data/tokens/val \
  --save-dir checkpoints/run5_tr_fi \
  2>&1 | tee logs/run5.log" ENTER

echo "=== Eğitim tmux 'run5' oturumunda başlatıldı ==="
echo "    Kontrol: tmux attach -t run5"
echo "    Log:     tail -f logs/run5.log"
