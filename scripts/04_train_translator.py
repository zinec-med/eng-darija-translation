#!/usr/bin/env python3
"""Fine-tune pruned compact MarianMT models (EN->ARY or ARY->EN) on our 622k Arabic-script
Moroccan Darija <-> English corpus using NMT production best practices:
  - SentencePiece vocabulary-restricted encoding (~0% <unk>)
  - Quality-weighted sampling (curated Moroccan Darija + diverse general corpus)
  - Length-bucketed dynamic batching (minimizes padding, ~2x faster CPU training)
  - Label-smoothed Cross-Entropy (eps=0.1), AdamW (betas=0.9,0.98), cosine LR + warmup
  - Periodic validation loss + chrF++ / BLEU evaluation & best-checkpoint saving
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pyarrow.parquet as pq
import sacrebleu
import sentencepiece as spm
import torch
import torch.nn.functional as F
from transformers import MarianMTModel

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"


class RestrictedMarianTokenizer:
    """Fast, exact Marian tokenizer using SentencePiece SetVocabulary + pruned vocab.json."""

    def __init__(self, model_dir: Path) -> None:
        with (model_dir / "vocab.json").open("r", encoding="utf-8") as f:
            self.vocab: Dict[str, int] = json.load(f)
        self.id_to_piece = {idx: p for p, idx in self.vocab.items()}
        self.eos_id = self.vocab["</s>"]
        self.unk_id = self.vocab["<unk>"]
        self.pad_id = len(self.vocab) - 1

        self.sp_src = spm.SentencePieceProcessor(model_file=str(model_dir / "source.spm"))
        self.sp_tgt = spm.SentencePieceProcessor(model_file=str(model_dir / "target.spm"))

    def encode_src(self, text: str, max_len: int = 80) -> List[int]:
        pieces = self.sp_src.encode(text, out_type=str)
        ids = [self.vocab.get(p, self.unk_id) for p in pieces[: max_len - 1]]
        ids.append(self.eos_id)
        return ids

    def encode_tgt(self, text: str, max_len: int = 80) -> List[int]:
        pieces = self.sp_tgt.encode(text, out_type=str)
        ids = [self.vocab.get(p, self.unk_id) for p in pieces[: max_len - 1]]
        ids.append(self.eos_id)
        return ids

    def decode_tgt(self, ids: List[int]) -> str:
        pieces = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx == self.pad_id:
                continue
            pieces.append(self.id_to_piece.get(idx, ""))
        return self.sp_tgt.decode(pieces)


def build_length_bucketed_batches(
    pairs: List[Tuple[List[int], List[int]]],
    batch_size: int,
    rng: random.Random,
    mega_batch_mult: int = 50,
    max_tokens: int = 0,
) -> List[List[Tuple[List[int], List[int]]]]:
    """Sortish length-bucketed batching (fixed size or dynamic token budget) for fast CPU training."""
    idxs = list(range(len(pairs)))
    rng.shuffle(idxs)
    mega_size = max(batch_size * mega_batch_mult, 1500)
    batches: List[List[Tuple[List[int], List[int]]]] = []
    for start in range(0, len(idxs), mega_size):
        chunk = [pairs[i] for i in idxs[start : start + mega_size]]
        chunk.sort(key=lambda x: max(len(x[0]), len(x[1])))
        if max_tokens > 0:
            cur: List[Tuple[List[int], List[int]]] = []
            cur_max_l = 0
            for item in chunk:
                l = max(len(item[0]), len(item[1]))
                new_max = max(cur_max_l, l)
                if cur and ((len(cur) + 1) * new_max > max_tokens or len(cur) >= 48):
                    if len(cur) >= 4:
                        batches.append(cur)
                    cur = [item]
                    cur_max_l = l
                else:
                    cur.append(item)
                    cur_max_l = new_max
            if len(cur) >= 4:
                batches.append(cur)
        else:
            for b_start in range(0, len(chunk), batch_size):
                b = chunk[b_start : b_start + batch_size]
                if len(b) >= 4:
                    batches.append(b)
    rng.shuffle(batches)
    return batches


def collate_batch(
    batch: List[Tuple[List[int], List[int]]],
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_s = max(len(x[0]) for x in batch)
    max_t = max(len(x[1]) for x in batch)
    bsz = len(batch)

    input_ids = torch.full((bsz, max_s), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_s), dtype=torch.long)
    labels = torch.full((bsz, max_t), -100, dtype=torch.long)

    for i, (s, t) in enumerate(batch):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, : len(s)] = 1
        labels[i, : len(t)] = torch.tensor(t, dtype=torch.long)
    return input_ids, attn_mask, labels


@torch.no_grad()
def evaluate_model(
    model: MarianMTModel,
    tok: RestrictedMarianTokenizer,
    val_src_texts: List[str],
    val_tgt_texts: List[str],
    max_len: int = 80,
) -> Dict:
    model.eval()
    # 1. Validation cross-entropy loss on 200 pairs
    val_pairs = [(tok.encode_src(s, max_len), tok.encode_tgt(t, max_len)) for s, t in zip(val_src_texts[:200], val_tgt_texts[:200])]
    total_loss = 0.0
    n_batches = 0
    for i in range(0, len(val_pairs), 32):
        inp, mask, lbl = collate_batch(val_pairs[i : i + 32], tok.pad_id)
        out = model(input_ids=inp, attention_mask=mask, labels=lbl)
        total_loss += float(out.loss.item())
        n_batches += 1
    val_loss = total_loss / max(n_batches, 1)

    # 2. Greedy generation BLEU / chrF++ on 100 val pairs
    eval_n = min(100, len(val_src_texts))
    hyps: List[str] = []
    for i in range(0, eval_n, 25):
        batch_src = [tok.encode_src(s, max_len) for s in val_src_texts[i : i + 25]]
        max_s = max(len(x) for x in batch_src)
        inp = torch.full((len(batch_src), max_s), tok.pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch_src), max_s), dtype=torch.long)
        for j, s in enumerate(batch_src):
            inp[j, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[j, : len(s)] = 1
        gen = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=96,
            num_beams=1,
            do_sample=False,
        )
        for row in gen.tolist():
            # Strip leading decoder_start_token_id
            if row and row[0] == tok.pad_id:
                row = row[1:]
            hyps.append(tok.decode_tgt(row))

    refs = val_tgt_texts[:eval_n]
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    model.train()
    return {
        "val_loss": round(val_loss, 4),
        "val_bleu": round(bleu, 2),
        "val_chrf++": round(chrf, 2),
        "samples": list(zip(val_src_texts[:4], refs[:4], hyps[:4])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=["en_to_ary", "ary_to_en"], required=True)
    parser.add_argument("--init_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--train_parquet", type=str, default=str(PROC_DIR / "train_ar.parquet"))
    parser.add_argument("--max_samples", type=int, default=40000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max_len", type=int, default=64)
    parser.add_argument("--max_tokens", type=int, default=0, help="Dynamic token budget per micro-batch (overrides fixed batch_size for long sequences)")
    parser.add_argument("--q3_ratio", type=float, default=0.5, help="Fraction of sampled rows reserved for quality>=3 examples")
    parser.add_argument("--eval_every_steps", type=int, default=250)
    parser.add_argument("--max_minutes", type=float, default=22.0)
    parser.add_argument("--reward_weighting", action="store_true", help="Enable focal/hardness reward-weighted sequence loss")
    parser.add_argument("--save_last", action="store_true", help="Always save final checkpoint at end of stage")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(os.cpu_count() or 4)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    init_dir = Path(args.init_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer & allowlist assets to out_dir upfront (skip if resuming in-place)
    if init_dir.resolve() != out_dir.resolve():
        for fn in ["vocab.json", "source.spm", "target.spm", "tokenizer_config.json", "generation_config.json", "src_vocab_allowlist.txt", "tgt_vocab_allowlist.txt", "prune_meta.json"]:
            if (init_dir / fn).exists():
                shutil.copy2(init_dir / fn, out_dir / fn)

    tok = RestrictedMarianTokenizer(init_dir)
    print(f"[{args.direction}] Loading pruned model from {init_dir}...")
    model = MarianMTModel.from_pretrained(str(init_dir))
    model.config.use_cache = False
    model.generation_config.bad_words_ids = [[tok.pad_id]]
    model.generation_config.pad_token_id = tok.pad_id
    model.generation_config.decoder_start_token_id = tok.pad_id
    model.generation_config.eos_token_id = tok.eos_id
    model.generation_config.forced_eos_token_id = tok.eos_id

    # Load quality-weighted training data (strictly Arabic-script Darija)
    print(f"[{args.direction}] Loading {args.train_parquet} and selecting {args.max_samples:,} high-signal pairs...")
    train_tbl = pq.read_table(args.train_parquet, columns=["en", "ary", "quality"])
    en_all = train_tbl["en"].to_pylist()
    ary_all = train_tbl["ary"].to_pylist()
    qual_all = train_tbl["quality"].to_pylist()

    # Prioritize quality=3 (curated Moroccan Darija / targeted discourse) + diverse replay
    q3_indices = [i for i, q in enumerate(qual_all) if q >= 3]
    q2_indices = [i for i, q in enumerate(qual_all) if q < 3]
    rng.shuffle(q3_indices)
    rng.shuffle(q2_indices)

    n_q3 = min(len(q3_indices), int(args.max_samples * args.q3_ratio))
    n_q2 = min(len(q2_indices), args.max_samples - n_q3)
    # If q2 ran short, top up from remaining q3
    if n_q3 + n_q2 < args.max_samples and len(q3_indices) > n_q3:
        n_q3 = min(len(q3_indices), args.max_samples - n_q2)
    selected = q3_indices[:n_q3] + q2_indices[:n_q2]
    rng.shuffle(selected)

    print(f"[{args.direction}] Tokenizing {len(selected):,} pairs (q3={n_q3:,}, q2={n_q2:,})...")
    encoded_pairs: List[Tuple[List[int], List[int]]] = []
    unk_count = 0
    tok_count = 0
    for idx in selected:
        src_txt = en_all[idx] if args.direction == "en_to_ary" else ary_all[idx]
        tgt_txt = ary_all[idx] if args.direction == "en_to_ary" else en_all[idx]
        s_ids = tok.encode_src(src_txt, max_len=args.max_len)
        t_ids = tok.encode_tgt(tgt_txt, max_len=args.max_len)
        if len(s_ids) < 3 or len(t_ids) < 3:
            continue
        unk_count += s_ids.count(tok.unk_id) + t_ids.count(tok.unk_id)
        tok_count += len(s_ids) + len(t_ids)
        encoded_pairs.append((s_ids, t_ids))
    print(f"[{args.direction}] Ready {len(encoded_pairs):,} tokenized pairs | UNK rate: {100.0 * unk_count / max(tok_count, 1):.4f}%")

    # Load validation set
    val_tbl = pq.read_table(PROC_DIR / "val_ar.parquet", columns=["en", "ary"])
    val_en = val_tbl["en"].to_pylist()[:250]
    val_ary = val_tbl["ary"].to_pylist()[:250]
    val_src = val_en if args.direction == "en_to_ary" else val_ary
    val_tgt = val_ary if args.direction == "en_to_ary" else val_en

    # Baseline eval BEFORE fine-tuning (right after pruning)
    print(f"[{args.direction}] Evaluating pruned model BEFORE fine-tuning...")
    init_eval = evaluate_model(model, tok, val_src, val_tgt, max_len=args.max_len)
    print(f"  [Step 0] val_loss={init_eval['val_loss']} | val_BLEU={init_eval['val_bleu']} | val_chrF++={init_eval['val_chrf++']}")

    # Optimizer & Cosine LR scheduler
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    param_groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.98), eps=1e-8)

    sample_batches = build_length_bucketed_batches(encoded_pairs, args.batch_size, rng, max_tokens=args.max_tokens)
    batches_per_epoch = max(1, len(sample_batches))
    total_opt_steps = max(1, (batches_per_epoch * args.epochs) // args.grad_accum)
    warmup_steps = max(20, int(total_opt_steps * 0.08))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history = [{"step": 0, **init_eval}]
    best_chrf = init_eval["val_chrf++"]
    best_loss = init_eval["val_loss"]
    model.save_pretrained(str(out_dir), safe_serialization=True)

    start_time = time.perf_counter()
    global_step = 0
    micro_step = 0
    running_loss = 0.0
    samples_seen = 0
    stop_training = False

    model.train()
    optimizer.zero_grad()

    for epoch in range(args.epochs):
        if stop_training:
            break
        batches = sample_batches if epoch == 0 else build_length_bucketed_batches(encoded_pairs, args.batch_size, rng, max_tokens=args.max_tokens)
        print(f"[{args.direction}] Epoch {epoch+1}/{args.epochs} ({len(batches)} micro-batches, max_tokens={args.max_tokens})...")
        for batch in batches:
            inp, mask, lbl = collate_batch(batch, tok.pad_id)
            out = model(input_ids=inp, attention_mask=mask, labels=lbl)
            # Label smoothing loss (eps=0.1) with optional sequence-level hardness/reward weighting
            logits = out.logits
            if args.reward_weighting:
                bsz, seq_len, vocab_n = logits.shape
                tok_loss = F.cross_entropy(
                    logits.view(-1, vocab_n),
                    lbl.view(-1),
                    ignore_index=-100,
                    label_smoothing=0.1,
                    reduction="none",
                ).view(bsz, seq_len)
                valid_mask = (lbl != -100).float()
                seq_loss = (tok_loss * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1.0)
                # Reward/Hardness weighting: smoothly upweight harder sentences (up to 1.8x)
                with torch.no_grad():
                    excess = (seq_loss - seq_loss.mean()).clamp(min=-0.5, max=2.0)
                    weights = (1.0 + 0.4 * excess).clamp(min=0.7, max=1.8)
                    weights = weights / weights.mean()
                loss = (seq_loss * weights).mean()
            else:
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    lbl.view(-1),
                    ignore_index=-100,
                    label_smoothing=0.1,
                )
            (loss / args.grad_accum).backward()
            running_loss += float(loss.item())
            samples_seen += len(batch)
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 25 == 0:
                    elapsed_min = (time.perf_counter() - start_time) / 60.0
                    avg_loss = running_loss / (25 * args.grad_accum)
                    running_loss = 0.0
                    sps = samples_seen / max(time.perf_counter() - start_time, 1e-6)
                    print(
                        f"  step={global_step:4d}/{total_opt_steps} | loss={avg_loss:.4f} | "
                        f"lr={scheduler.get_last_lr()[0]:.2e} | {sps:.1f} samp/s | {elapsed_min:.1f}m"
                    )

                if global_step % args.eval_every_steps == 0:
                    ev = evaluate_model(model, tok, val_src, val_tgt, max_len=args.max_len)
                    history.append({"step": global_step, **ev})
                    print(
                        f"  >>> [EVAL step={global_step}] val_loss={ev['val_loss']} | "
                        f"val_BLEU={ev['val_bleu']} | val_chrF++={ev['val_chrf++']}"
                    )
                    for s, r, h in ev["samples"][:2]:
                        print(f"      SRC: {s[:80]}")
                        print(f"      REF: {r[:80]}")
                        print(f"      HYP: {h[:80]}")
                    if ev["val_chrf++"] >= best_chrf or ev["val_loss"] < best_loss:
                        best_chrf = max(best_chrf, ev["val_chrf++"])
                        best_loss = min(best_loss, ev["val_loss"])
                        model.save_pretrained(str(out_dir), safe_serialization=True)
                        print(f"      Saved new best checkpoint -> {out_dir}")

                if (time.perf_counter() - start_time) / 60.0 >= args.max_minutes:
                    print(f"[{args.direction}] Reached time budget ({args.max_minutes}m) at step {global_step}.")
                    stop_training = True
                    break

    # Final evaluation
    final_eval = evaluate_model(model, tok, val_src, val_tgt, max_len=args.max_len)
    history.append({"step": global_step, "final": True, **final_eval})
    print(
        f"[{args.direction}] FINAL step={global_step} | val_loss={final_eval['val_loss']} | "
        f"val_BLEU={final_eval['val_bleu']} | val_chrF++={final_eval['val_chrf++']}"
    )
    if args.save_last or final_eval["val_chrf++"] >= best_chrf or final_eval["val_loss"] < best_loss:
        model.save_pretrained(str(out_dir), safe_serialization=True)
        print(f"Saved final checkpoint -> {out_dir}")

    report_path = REPORT_DIR / f"train_{args.direction}.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "direction": args.direction,
                "samples_seen": samples_seen,
                "global_steps": global_step,
                "elapsed_minutes": round((time.perf_counter() - start_time) / 60.0, 2),
                "history": history,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved training report -> {report_path}")


if __name__ == "__main__":
    main()
