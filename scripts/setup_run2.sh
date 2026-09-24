#!/bin/bash
# Run 2: Türkçe %80 + Azerice %20 — 20B token
# Çalıştır: bash scripts/setup_run2.sh

set -e
cd ~/llamaturk2
mkdir -p logs /data/tokens

echo "=== Run 2: Tokenizasyon başlıyor ==="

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

# Azerice (4B token)
python3 experiments/tokenize_dataset.py \
  --dataset HuggingFaceFW/fineweb-2 \
  --subset azj_Latn \
  --text-column text \
  --target-tokens 4_000_000_000 \
  --output-dir /data/tokens/azerbaijani

echo "=== Karıştırma başlıyor ==="

python3 experiments/mix_datasets.py \
  --source /data/tokens/turkish 8000000000 \
  --source /data/tokens/azerbaijani 2000000000 \
  --output-dir /data/tokens/run2_tr_az \
  --seed 42

# Kaynak dosyaları sil (disk alanı için)
rm -rf /data/tokens/turkish /data/tokens/azerbaijani

echo "=== Eğitim başlıyor ==="

tmux new-session -d -s run2
tmux send-keys -t run2 "python3 experiments/run_train.py \
  --config configs/base.yaml \
  --config configs/model_gemma4_small.yaml \
  --config configs/tokenizer_gemma4.yaml \
  --config configs/run_main.yaml \
  --train-data /data/tokens/run2_tr_az \
  --val-data /data/tokens/val \
  --save-dir checkpoints/run2_tr_az \
  2>&1 | tee logs/run2.log" ENTER

echo "=== Eğitim tmux 'run2' oturumunda başlatıldı ==="
echo "    Kontrol: tmux attach -t run2"
echo "    Log:     tail -f logs/run2.log"
