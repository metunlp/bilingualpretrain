from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from models.builder import build_model
from data.dataloader import build_dataloader, build_hf_dataloader
from modules.tokenizer import build_tokenizer
from utils.config import load_and_merge_configs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", action="append", required=True, help="YAML config path; pass multiple times.")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint path.")
    parser.add_argument("--val-data", default=None, help="Optional validation text directory.")
    parser.add_argument("--hf-dataset", default=None, help="HF dataset for streaming eval, e.g. musabg/wikipedia-oscar-tr.")
    parser.add_argument("--hf-skip", type=int, default=0, help="Docs to skip before eval window.")
    parser.add_argument("--hf-max-val-samples", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--xcopa", action="store_true", help="Run zero-shot XCOPA-TR eval (validation split, n=100).")
    parser.add_argument("--xcopa-test", action="store_true", help="Run zero-shot XCOPA-TR eval (test split, n=500, daha düşük gürültü).")
    parser.add_argument("--xnli", action="store_true", help="Run zero-shot XNLI-TR eval (test split, n=5010, 3-sınıf).")
    parser.add_argument("--snli", action="store_true", help="Run zero-shot SNLI-TR eval (test split, ~9824 geçerli, 3-sınıf; XNLI ile aynı yöntem).")
    parser.add_argument("--belebele", action="store_true", help="Run zero-shot Belebele-TR eval (test split, n=900, 4 şık).")
    return parser.parse_args()


@torch.no_grad()
def evaluate_validation(model: torch.nn.Module, loader, device: torch.device, num_batches: int) -> None:
    model.eval()
    losses = []
    for idx, batch in enumerate(loader):
        if idx >= num_batches:
            break
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        word_ids = batch.get("word_ids")
        if word_ids is not None:
            word_ids = word_ids.to(device)
        output = model(input_ids=input_ids, targets=targets, word_ids=word_ids)
        losses.append(float(output.ce_loss.detach().cpu()))
    if losses:
        mean_loss = sum(losses) / len(losses)
        print(f"validation_ce_loss={mean_loss:.4f} validation_ppl={math.exp(min(mean_loss, 20)):.2f}")


@torch.no_grad()
def long_context_test(model: torch.nn.Module, device: torch.device, seq_len: int, vocab_size: int) -> None:
    test_len = min(seq_len, model.max_seq_len)
    pattern = torch.arange(test_len, device=device) % vocab_size
    input_ids = pattern.unsqueeze(0)
    output = model(input_ids=input_ids, targets=input_ids)
    print(f"long_context_test seq_len={test_len} loss={float(output.ce_loss):.4f}")


@torch.no_grad()
def retrieval_style_test(model: torch.nn.Module, device: torch.device, vocab_size: int) -> None:
    prefix = torch.tensor([11, 22, 33, 44, 55], device=device)
    filler = torch.arange(64, device=device) % vocab_size
    sentinel = torch.tensor([123, 124, 125], device=device)
    seq = torch.cat([prefix, filler, sentinel, filler, sentinel])
    seq = seq[: model.max_seq_len]
    input_ids = seq.unsqueeze(0)
    output = model(input_ids=input_ids, targets=input_ids)
    print(f"retrieval_style_test seq_len={input_ids.size(1)} loss={float(output.ce_loss):.4f}")


@torch.no_grad()
def _continuation_loglik(model, tokenizer, device, max_seq_len: int, prefix: str, continuation: str) -> float:
    """log P(continuation | prefix) — sadece continuation token'larının toplam log-likelihood'u.

    XCOPA fonksiyonundaki mantığın paylaşılan hali. Tam dizi:
    [BOS] + prefix_tokens + continuation_tokens + [EOS]; EOS skora katılmaz.
    prefix ve continuation arasında ayraç (boşluk vs) çağıran tarafından verilir.
    """
    raw_prefix_ids  = tokenizer.tokenizer.encode(prefix, add_special_tokens=False)
    cont_start_idx  = 1 + len(raw_prefix_ids)  # BOS + prefix token sayısı

    ids = tokenizer.encode(prefix + continuation)  # BOS+EOS dahil
    if len(ids) > max_seq_len:
        ids = ids[:max_seq_len]

    input_ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    logits    = model(input_ids=input_ids).logits

    log_probs    = torch.log_softmax(logits[0], dim=-1)
    target_ids   = input_ids[0, 1:]
    per_token_lp = log_probs[:-1].gather(1, target_ids.unsqueeze(1)).squeeze(1)

    lp_start = min(cont_start_idx - 1, per_token_lp.size(0))
    lp_end   = per_token_lp.size(0)
    if ids[-1] == tokenizer.eos_token_id:
        lp_end -= 1

    if lp_start >= lp_end:
        return float("-inf")
    return per_token_lp[lp_start:lp_end].sum().item()


@torch.no_grad()
def evaluate_xnli(model: torch.nn.Module, tokenizer, device: torch.device, max_seq_len: int, split: str = "test") -> None:
    """Zero-shot log-likelihood eval on XNLI-TR (test split, 5010 örnek; chance=0.333).

    3-sınıf doğal dil çıkarımı. Her label için bir bağlaç (verbalizer) ile
    "premise, <bağlaç>, hypothesis" dizisi kurulur; hypothesis token'larının
    log-likelihood'u skorlanır, en yüksek olan label seçilir.
    Verbalizer'lar lm-eval'in Yes/Also/No şablonunun Türkçe karşılığı.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("xnli_eval: pip install datasets")
        return

    # label: 0=entailment, 1=neutral, 2=contradiction
    verbalizers = {0: "Evet", 1: "Ayrıca", 2: "Hayır"}

    ds = load_dataset("facebook/xnli", "tr", split=split)
    correct = 0
    total = 0

    for example in ds:
        premise    = example["premise"].rstrip(" .")
        hypothesis = example["hypothesis"]
        label      = int(example["label"])

        scores = []
        for lbl in (0, 1, 2):
            prefix = f"{premise}, {verbalizers[lbl]}, "
            scores.append(_continuation_loglik(model, tokenizer, device, max_seq_len, prefix, hypothesis))

        predicted = int(max(range(3), key=lambda i: scores[i]))
        if predicted == label:
            correct += 1
        total += 1

    acc = correct / total if total > 0 else 0.0
    print(f"xnli_tr_accuracy={acc:.4f} ({correct}/{total})")


@torch.no_grad()
def evaluate_snli(model: torch.nn.Module, tokenizer, device: torch.device, max_seq_len: int) -> None:
    """Zero-shot log-likelihood eval on SNLI-TR (boun-tabi/nli_tr, snli_tr config, test split).

    XNLI ile BİREBİR aynı yöntem: aynı verbalizer'lar, aynı template, aynı sum-tabanlı
    _continuation_loglik. Amaç XNLI bulgusunu ikinci bağımsız bir NLI setiyle doğrulamak.
    Tek farklar: (1) script yerine parquet branch'inden yükleme, (2) label==-1 (annotator
    anlaşamamış) örnekleri filtrele. Test split ~10000, filtre sonrası ~9824 geçerli örnek.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("snli_eval: pip install datasets")
        return

    # label: 0=entailment, 1=neutral, 2=contradiction (XNLI ile aynı)
    verbalizers = {0: "Evet", 1: "Ayrıca", 2: "Hayır"}

    # Script-based dataset; parquet conversion branch'inden doğrudan oku (script'i atla).
    ds = load_dataset(
        "parquet",
        data_files="hf://datasets/boun-tabi/nli_tr@refs/convert/parquet/snli_tr/test/*.parquet",
        split="train",
    )
    correct = 0
    total = 0

    for example in ds:
        label = int(example["label"])
        if label == -1:  # annotator anlaşamamış -> atla
            continue

        premise    = example["premise"].rstrip(" .")
        hypothesis = example["hypothesis"]

        scores = []
        for lbl in (0, 1, 2):
            prefix = f"{premise}, {verbalizers[lbl]}, "
            scores.append(_continuation_loglik(model, tokenizer, device, max_seq_len, prefix, hypothesis))

        predicted = int(max(range(3), key=lambda i: scores[i]))
        if predicted == label:
            correct += 1
        total += 1

    acc = correct / total if total > 0 else 0.0
    print(f"snli_tr_accuracy={acc:.4f} ({correct}/{total})")


@torch.no_grad()
def evaluate_belebele(model: torch.nn.Module, tokenizer, device: torch.device, max_seq_len: int, split: str = "test") -> None:
    """Zero-shot log-likelihood eval on Belebele-TR (test split, 900 örnek; chance=0.25).

    Okuduğunu anlama, 4 şıklı. Her şık için "passage + soru + cevap" dizisi kurulur;
    cevap token'larının log-likelihood'u skorlanır, en yüksek olan şık seçilir.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("belebele_eval: pip install datasets")
        return

    ds = load_dataset("facebook/belebele", "tur_Latn", split=split)
    correct = 0
    total = 0

    for example in ds:
        passage  = example["flores_passage"]
        question = example["question"]
        answers  = [example["mc_answer1"], example["mc_answer2"],
                    example["mc_answer3"], example["mc_answer4"]]
        # correct_answer_num: "1".."4" (1-indexed)
        gold = int(example["correct_answer_num"]) - 1

        prefix = f"{passage}\nSoru: {question}\nCevap: "
        scores = [_continuation_loglik(model, tokenizer, device, max_seq_len, prefix, ans)
                  for ans in answers]

        predicted = int(max(range(4), key=lambda i: scores[i]))
        if predicted == gold:
            correct += 1
        total += 1

    acc = correct / total if total > 0 else 0.0
    print(f"belebele_tr_accuracy={acc:.4f} ({correct}/{total})")


@torch.no_grad()
def evaluate_xcopa(model: torch.nn.Module, tokenizer, device: torch.device, max_seq_len: int, split: str = "validation") -> None:
    """Zero-shot log-likelihood evaluation on XCOPA-TR (default: validation split, 100 örnek).

    Her örnek için premise + choice1 ve premise + choice2 dizilerini tokenize eder,
    sadece choice token'larının log-likelihood'unu toplar, yüksek olanı tahmin kabul eder.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("xcopa_eval: pip install datasets")
        return

    ds = load_dataset("cambridgeltl/xcopa", "tr", split=split)
    correct = 0
    total = 0

    for example in ds:
        premise = example["premise"]
        choices = [example["choice1"], example["choice2"]]
        label   = int(example["label"])

        # Premise'in tam dizideki token sayısını raw tokenizer ile bul.
        # tokenizer.encode() BOS+EOS ekliyor; raw encode sadece metin tokenlarını verir.
        # Tam dizide yapı: [BOS] + premise_tokens + choice_tokens + [EOS]
        raw_premise_ids  = tokenizer.tokenizer.encode(premise + " ", add_special_tokens=False)
        choice_start_idx = 1 + len(raw_premise_ids)

        scores = []
        for choice in choices:
            ids = tokenizer.encode(premise + " " + choice)  # list[int], BOS+EOS dahil

            if len(ids) > max_seq_len:
                ids = ids[:max_seq_len]

            input_ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
            logits    = model(input_ids=input_ids).logits      # [1, seq_len, vocab_size]

            # per_token_lp[i] = log P(ids[i+1] | ids[0..i])
            log_probs    = torch.log_softmax(logits[0], dim=-1)
            target_ids   = input_ids[0, 1:]
            per_token_lp = log_probs[:-1].gather(1, target_ids.unsqueeze(1)).squeeze(1)

            # Sadece choice token'larının log P'sini topla; EOS'u skora katma.
            lp_start = min(choice_start_idx - 1, per_token_lp.size(0))
            lp_end   = per_token_lp.size(0)
            if ids[-1] == tokenizer.eos_token_id:
                lp_end -= 1

            if lp_start >= lp_end:
                scores.append(float("-inf"))
            else:
                scores.append(per_token_lp[lp_start:lp_end].sum().item())

        predicted = 0 if scores[0] >= scores[1] else 1
        if predicted == label:
            correct += 1
        total += 1

    acc = correct / total if total > 0 else 0.0
    print(f"xcopa_tr_accuracy={acc:.4f} ({correct}/{total})")


@torch.no_grad()
def evaluate_xcopa_test(model: torch.nn.Module, tokenizer, device: torch.device, max_seq_len: int) -> None:
    """XCOPA-TR test split (500 örnek) üzerinde zero-shot eval.

    Aynı log-likelihood yöntemi, daha büyük örneklem -> daha düşük standart hata
    (n=500 icin ~±2.2 puan, n=100'deki ~±5 puana kıyasla). lm-eval-harness de
    XCOPA'yı test split üzerinde raporlar.
    """
    evaluate_xcopa(model, tokenizer, device, max_seq_len, split="test")


def main() -> None:
    args = parse_args()
    config = load_and_merge_configs(args.config)
    data_cfg = config.get("data", {})
    tokenizer = build_tokenizer(config)
    config["model"]["vocab_size"] = tokenizer.vocab_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"loaded checkpoint: {args.checkpoint}")

    val_loader = None
    if args.val_data:
        val_loader = build_dataloader(
            data_dir=args.val_data,
            tokenizer=tokenizer,
            seq_len=config["model"]["max_seq_len"],
            batch_size=config["training"].get("eval_batch_size", config["training"]["batch_size"]),
            num_workers=config["training"].get("num_workers", 0),
            dataset_type=data_cfg.get("dataset_type", "auto"),
            text_column=data_cfg.get("text_column", "text"),
            parquet_batch_size=int(data_cfg.get("parquet_batch_size", 1024)),
            repeat=False,
            seed=int(config.get("seed", 42)),
            sources=data_cfg.get("val_sources", data_cfg.get("sources")),
            hf_repo_id=data_cfg.get("val_hf_repo_id", data_cfg.get("hf_repo_id")),
            hf_config_name=data_cfg.get("val_hf_config_name", data_cfg.get("hf_config_name")),
            hf_split=data_cfg.get("val_hf_split", data_cfg.get("hf_split", "train")),
            text_fields=data_cfg.get("val_text_fields", data_cfg.get("text_fields")),
        )
    elif args.hf_dataset:
        val_loader = build_hf_dataloader(
            dataset_name=args.hf_dataset,
            split="train",
            tokenizer=tokenizer,
            seq_len=config["model"]["max_seq_len"],
            batch_size=config["training"].get("eval_batch_size", config["training"]["batch_size"]),
            num_workers=config["training"].get("num_workers", 0),
            text_column=data_cfg.get("text_column", "text"),
            skip=args.hf_skip,
            max_samples=args.hf_max_val_samples,
            repeat=False,
        )
    if val_loader is not None:
        evaluate_validation(model, val_loader, device, args.eval_batches)

    long_context_test(model, device, seq_len=min(config["model"]["max_seq_len"], 4096), vocab_size=tokenizer.vocab_size)
    retrieval_style_test(model, device, vocab_size=tokenizer.vocab_size)

    if args.xcopa:
        evaluate_xcopa(model, tokenizer, device, max_seq_len=config["model"]["max_seq_len"])
    if args.xcopa_test:
        evaluate_xcopa_test(model, tokenizer, device, max_seq_len=config["model"]["max_seq_len"])
    if args.xnli:
        evaluate_xnli(model, tokenizer, device, max_seq_len=config["model"]["max_seq_len"])
    if args.snli:
        evaluate_snli(model, tokenizer, device, max_seq_len=config["model"]["max_seq_len"])
    if args.belebele:
        evaluate_belebele(model, tokenizer, device, max_seq_len=config["model"]["max_seq_len"])


if __name__ == "__main__":
    main()
