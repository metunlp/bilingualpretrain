#!/bin/bash
# Run 3: Türkçe %80 + Fransızca %20 — 20B token
# Çalıştır: bash scripts/setup_run3.sh

set -e
cd ~/llamaturk2
mkdir -p logs /data/tokens

echo "=== Run 3: Tokenizasyon başlıyor ==="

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

# Fransızca (4B token)
python3 experiments/tokenize_dataset.py \
  --dataset HuggingFaceFW/fineweb-2 \
  --subset fra_Latn \
  --text-column text \
  --target-tokens 4_000_000_000 \
  --output-dir /data/tokens/french

echo "=== Karıştırma başlıyor ==="

python3 experiments/mix_datasets.py \
  --source /data/tokens/turkish 8000000000 \
  --source /data/tokens/french 2000000000 \
  --output-dir /data/tokens/run3_tr_fr \
  --seed 42

rm -rf /data/tokens/turkish /data/tokens/french

echo "=== Eğitim başlıyor ==="

tmux new-session -d -s run3
tmux send-keys -t run3 "python3 experiments/run_train.py \
  --config configs/base.yaml \
  --config configs/model_gemma4_small.yaml \
  --config configs/tokenizer_gemma4.yaml \
  --config configs/run_main.yaml \
  --train-data /data/tokens/run3_tr_fr \
  --val-data /data/tokens/val \
  --save-dir checkpoints/run3_tr_fr \
  2>&1 | tee logs/run3.log" ENTER

echo "=== Eğitim tmux 'run3' oturumunda başlatıldı ==="
echo "    Kontrol: tmux attach -t run3"
echo "    Log:     tail -f logs/run3.log"
