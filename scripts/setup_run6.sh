#!/bin/bash
# Run 6: Sadece Türkçe — 8B token (run1'in daha kısa token bütçeli varyantı)
# Aynı veri/mimari, sadece configs/run_main.yaml yerine
# configs/run6_tr_8b.yaml kullanılıyor (max_steps 153000 -> 122000).
# Çalıştır: bash scripts/setup_run6.sh

set -e
cd ~/llamaturk2
mkdir -p logs

echo "=== Run 6: run1 ile aynı veri (TR-only), 8B token bütçesiyle eğitim ==="

tmux new-session -d -s run6
tmux send-keys -t run6 "python3 experiments/run_train.py \
  --config configs/base.yaml \
  --config configs/model_gemma4_small.yaml \
  --config configs/tokenizer_gemma4.yaml \
  --config configs/run6_tr_8b.yaml \
  --train-data /data/tokens/run1_tr \
  --val-data /data/tokens/val \
  --save-dir checkpoints/run6_tr_8b \
  2>&1 | tee logs/run6.log" ENTER

echo "=== Eğitim tmux 'run6' oturumunda başlatıldı ==="
echo "    Kontrol: tmux attach -t run6"
echo "    Log:     tail -f logs/run6.log"
