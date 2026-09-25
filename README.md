# Bilingual Pretraining — Camera-Ready Code Release

This repository contains the code used to produce the experiments in
"Impact of Bilingual Corpus on Pretraining Large Language Models: An
Analysis for Turkish", accepted at the MRL Workshop, co-located with
EMNLP 2026 (Budapest).

Only the code paths that were functionally executed to produce the
paper's results are included here. For a detailed account of what is
included/excluded and why, see [`CAMERA_READY_FILES.md`](CAMERA_READY_FILES.md).
For an explanation of how much of the underlying shared codebase was
actually exercised at runtime (as opposed to merely present due to
Python's import mechanics), see
[`REPO_KOD_KULLANIM_ACIKLAMASI.md`](REPO_KOD_KULLANIM_ACIKLAMASI.md).

## What's in here

```
configs/       Base + run-specific YAML configs (model, tokenizer, data, training)
data/          Dataset classes and dataloader used by the training runs
models/        Model architecture (Gemma-4-style)
modules/       Positional encoding (RoPE) and tokenizer modules
training/      Training loop
experiments/   Training entry point, evaluation script, data prep utilities
scripts/       End-to-end setup scripts for each run (tokenize -> mix -> train)
requirements.txt
```

## Setup

```bash
conda create -n bilingualpretrain python=3.10
conda activate bilingualpretrain
pip install -r requirements.txt
huggingface-cli login
```

## Experiments

The paper reports six main runs plus two follow-up sweeps.

| Run  | Mixture (TR/other) | Token budget | Config |
|------|---------------------|--------------|--------|
| run1 | TR only             | 10B          | `configs/run_main.yaml` |
| run2 | TR/AZ               | 10B          | `configs/run_main.yaml` |
| run3 | TR/FR               | 10B          | `configs/run_main.yaml` |
| run4 | TR/EN               | 10B          | `configs/run_main.yaml` |
| run5 | TR/FI               | 10B          | `configs/run_main.yaml` |
| run6 | TR only             | 8B           | `configs/run6_tr_8b.yaml` |

Each run is reproduced with its corresponding setup script:

```bash
bash scripts/setup_run1.sh
bash scripts/setup_run2.sh
bash scripts/setup_run3.sh
bash scripts/setup_run4.sh
bash scripts/setup_run5.sh
bash scripts/setup_run6.sh
```

Each script tokenizes the relevant data, mixes sources according to
the run's language pair, and launches training via
`experiments/run_train.py` with the listed config.

### Phase 2 — mixture ratio sweep

Phase 2 sweeps the TR/other mixture ratio (90/10 and 70/30) across all
four language pairs (AZ, FR, EN, FI) at the same 10B-token budget as
run1-5. Configs live under `configs/p2_*.yaml`, e.g.:

```bash
python experiments/run_train.py --config configs/p2_tr_az_90_10.yaml
```

### Phase 3 — scaled runs

Phase 3 scales training to a 30B-token budget with a refined Turkish
corpus split, using `configs/p3_train.yaml` as the base, overridden by
a mixture-specific config, e.g.:

```bash
python experiments/run_train.py --config configs/p3_train.yaml --config configs/p3_tr_az_10.yaml
```

## Evaluation

Zero-shot evaluation (XNLI, SNLI, XCOPA, Belebele) is run with:

```bash
python experiments/run_eval.py --checkpoint <path_to_checkpoint> \
  --xnli --snli --xcopa-test --belebele
```

## Citation and results

This repository intentionally does not include result numbers,
author names, or a link to the paper. Please refer to the published
MRL 2026 workshop paper for full results, analysis, and citation
details.
