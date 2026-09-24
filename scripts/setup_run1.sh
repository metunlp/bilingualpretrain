#!/bin/bash
# Run 1: Sadece Türkçe — 20B token
# Çalıştır: bash scripts/setup_run1.sh

set -e
cd ~/llamaturk2
mkdir -p logs /data/tokens

echo "=== Run 1: Türkçe tokenizasyon başlıyor ==="

# Validation seti (250M token)
python3 experiments/tokenize_dataset.py \
  --dataset elifozgeyilmaz/turkish-hplt2-filtered \
  --text-column text \
  --target-tokens 250_000_000 \
  --output-dir /data/tokens/val

# Training verisi (20B token)
python3 experiments/tokenize_dataset.py \
  --dataset elifozgeyilmaz/turkish-hplt2-filtered \
  --text-column text \
  --target-tokens 20_000_000_000 \
  --output-dir /data/tokens/run1_tr

echo "=== Tokenizasyon tamamlandı, eğitim başlıyor ==="

tmux new-session -d -s run1
tmux send-keys -t run1 "python3 experiments/run_train.py \
  --config configs/base.yaml \
  --config configs/model_gemma4_small.yaml \
  --config configs/tokenizer_gemma4.yaml \
  --config configs/run_main.yaml \
  --train-data /data/tokens/run1_tr \
  --val-data /data/tokens/val \
  --save-dir checkpoints/run1_tr \
  2>&1 | tee logs/run1.log" ENTER

echo "=== Eğitim tmux 'run1' oturumunda başlatıldı ==="
echo "    Kontrol: tmux attach -t run1"
echo "    Log:     tail -f logs/run1.log"
