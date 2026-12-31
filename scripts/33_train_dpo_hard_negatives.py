"""Phase 3: Hard-Negative DPO (Direct Preference Optimization) for MarianMT on CPU.

Pipeline:
  1. Mines hard preference triplets (src, chosen=verified_gold, rejected=current_model_error)
     strictly from firewall-cleaned Gemini training pools (NEVER from eval/holdout/probes).
  2. Runs length-normalized Reference-KL DPO + SFT anchor loss:
       L = -log sigmoid(beta * ((log pi(y_w|x) - log pi_ref(y_w|x))
                              - (log pi(y_l|x) - log pi_ref(y_l|x))))
           + sft_alpha * NLL(y_w|x)
  3. Saves polished checkpoint ready for INT8 export & locked harness ratchet evaluation.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import ctranslate2
import numpy as np
import pandas as pd
import sacrebleu
import sentencepiece as spm
import torch
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from harness.contamination import ContaminationFirewall  # noqa: E402
from sllm_translator.normalizer import normalize_darija, normalize_english  # noqa: E402

NEG_EN_RE = re.compile(
    r"\b(?:no|not|never|nobody|nothing|none|neither|nor|without|n't|cannot|can't|won't|"
    r"don't|didn't|doesn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|wouldn't|couldn't|shouldn't)\b",
    re.I,
)
BAD_TRAP_RE = re.compile(r"\b(?:flip|trace|jealous|sensitive|disaster|disagression|relieving|invincing|rejewed|proposeds)\b", re.I)


def mine_hard_negatives(
    ct2_dir: Path,
    pool_rows: List[Dict[str, str]],
    max_triplets: int = 600,
    beam_size: int = 2,
) -> List[Dict[str, object]]:
    sp_src = spm.SentencePieceProcessor(model_file=str(ct2_dir / "source.spm"))
    sp_tgt = spm.SentencePieceProcessor(model_file=str(ct2_dir / "target.spm"))
    tr = ctranslate2.Translator(str(ct2_dir), device="cpu", compute_type="int8", intra_threads=4)

    srcs = [normalize_darija(r["ary"]) for r in pool_rows]
    refs = [normalize_english(r["en"]) for r in pool_rows]
    toks = [sp_src.encode(s, out_type=str) + ["</s>"] for s in srcs]

    t0 = time.perf_counter()
    res = tr.translate_batch(
        toks,
        beam_size=beam_size,
        max_decoding_length=180,
        repetition_penalty=1.0,
        no_repeat_ngram_size=5,
        length_penalty=1.05,
        coverage_penalty=0.0,
        max_batch_size=32,
    )
    hyps = [sp_tgt.decode(r.hypotheses[0]).strip() for r in res]
    print(f"Mined {len(hyps):,} candidate outputs via INT8 in {time.perf_counter() - t0:.1f}s")

    scored: List[Tuple[float, Dict[str, object]]] = []
    for src, ref, hyp in zip(srcs, refs, hyps):
        if not hyp or hyp.lower() == ref.lower():
            continue
        chrf = sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score
        neg_mismatch = bool(NEG_EN_RE.search(hyp)) != bool(NEG_EN_RE.search(ref))
        trap_hit = bool(BAD_TRAP_RE.search(hyp)) and not bool(BAD_TRAP_RE.search(ref))
        len_ratio = len(hyp.split()) / max(1, len(ref.split()))
        omission = len_ratio < 0.65 or len_ratio > 1.65

        # Priority score: lower chrF + critical error bonuses (highest priority = hardest real mistake)
        priority = (100.0 - chrf) + (25.0 if neg_mismatch else 0.0) + (20.0 if trap_hit else 0.0) + (15.0 if omission else 0.0)
        if chrf < 68.0 or neg_mismatch or trap_hit or omission:
            scored.append((
                priority,
                {
                    "src": src,
                    "chosen": ref,
                    "rejected": hyp,
                    "chrf": round(chrf, 2),
                    "neg_mismatch": neg_mismatch,
                    "trap_hit": trap_hit,
                },
            ))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected = [item for _, item in scored[:max_triplets]]
    neg_n = sum(1 for x in selected if x["neg_mismatch"])
    trap_n = sum(1 for x in selected if x["trap_hit"])
    avg_c = float(np.mean([x["chrf"] for x in selected])) if selected else 0.0
    print(f"Selected {len(selected)} hard preference triplets (avg_chrf={avg_c:.1f}, neg_mismatch={neg_n}, trap_hit={trap_n})")
    return selected


def seq_logprobs(model: AutoModelForSeq2SeqLM, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (length_normalized_logp [B], mean_nll [B]) for target labels (pad=-100)."""
    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    logits = out.logits  # [B, T, V]
    log_probs = F.log_softmax(logits, dim=-1)
    mask = (labels != -100)
    safe_labels = labels.masked_fill(~mask, 0)
    tok_lp = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    tok_lp = tok_lp * mask.float()
    lengths = mask.float().sum(dim=-1).clamp(min=1.0)
    avg_lp = tok_lp.sum(dim=-1) / lengths
    return avg_lp, -avg_lp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_dir", required=True)
    ap.add_argument("--ct2_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_triplets", type=int, default=600)
    ap.add_argument("--beta", type=float, default=0.20)
    ap.add_argument("--sft_alpha", type=float, default=0.30)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max_minutes", type=float, default=6.5)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(os.cpu_count() or 4)

    # 1. Gather ALL verified Gemini pairs (v11 + v12 + v13 + v14) and enforce Contamination Firewall
    pool: List[Dict[str, str]] = []
    seen = set()
    for pq_name in [
        "v14_phase2_verified.parquet",
        "v12_targeted_1000_verified.parquet",
        "gemini_distill_verified.parquet",
    ]:
        pq = ROOT / "data" / "processed" / pq_name
        if pq.exists():
            for row in pd.read_parquet(pq).to_dict("records"):
                a, e = str(row["ary"]).strip(), str(row["en"]).strip()
                if a and e and a not in seen:
                    seen.add(a)
                    pool.append({"ary": a, "en": e})
    pq13 = ROOT / "data" / "processed" / "train_v13_targeted.parquet"
    if pq13.exists():
        df13 = pd.read_parquet(pq13)
        df13 = df13[df13["source"].astype(str).str.startswith("v13_targeted:")].drop_duplicates(subset=["ary"])
        for row in df13.to_dict("records"):
            a, e = str(row["ary"]).strip(), str(row["en"]).strip()
            if a and e and a not in seen:
                seen.add(a)
                pool.append({"ary": a, "en": e})

    fw = ContaminationFirewall(max_jaccard=0.55, max_cosine=0.85, use_embeddings=True)
    clean_pool, fw_stats = fw.filter_pairs(pool)
    print(f"DPO mining pool after Contamination Firewall: {fw_stats}")

    triplets = mine_hard_negatives(Path(args.ct2_dir), clean_pool, max_triplets=args.max_triplets, beam_size=1)
    if not triplets:
        raise RuntimeError("No hard negatives found to train DPO!")

    # Save mined triplets metadata for auditability & reuse
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mined_triplets.json").write_text(json.dumps(triplets, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Load policy + frozen reference model
    tokenizer = AutoTokenizer.from_pretrained(args.init_dir)
    policy = AutoModelForSeq2SeqLM.from_pretrained(args.init_dir)
    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Pre-tokenize triplets
    enc_items = []
    for t in triplets:
        src_ids = tokenizer(t["src"], truncation=True, max_length=160).input_ids
        ch_ids = tokenizer(text_target=t["chosen"], truncation=True, max_length=160).input_ids
        rj_ids = tokenizer(text_target=t["rejected"], truncation=True, max_length=160).input_ids
        enc_items.append((src_ids, ch_ids, rj_ids))

    pad_id = tokenizer.pad_token_id
    def pad_batch(seqs: List[List[int]], pad_val: int) -> torch.Tensor:
        ml = max(len(s) for s in seqs)
        arr = torch.full((len(seqs), ml), pad_val, dtype=torch.long)
        for i, s in enumerate(seqs):
            arr[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return arr

    # Pre-compute reference logprobs ONCE (saves 50% CPU compute during DPO epochs!)
    print("Pre-computing frozen reference log-probabilities...")
    ref_ch_lps = []
    ref_rj_lps = []
    with torch.no_grad():
        for i in range(0, len(enc_items), 16):
            batch = enc_items[i : i + 16]
            s_t = pad_batch([b[0] for b in batch], pad_id)
            s_m = (s_t != pad_id).long()
            c_t = pad_batch([b[1] for b in batch], -100)
            r_t = pad_batch([b[2] for b in batch], -100)
            rc, _ = seq_logprobs(ref_model, s_t, s_m, c_t)
            rr, _ = seq_logprobs(ref_model, s_t, s_m, r_t)
            ref_ch_lps.extend(rc.tolist())
            ref_rj_lps.extend(rr.tolist())
    del ref_model

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
    total_opt_steps = max(1, (math.ceil(len(enc_items) / args.batch_size) * args.epochs) // args.grad_accum)
    t_start = time.perf_counter()
    opt_step = 0
    policy.train()

    print(f"Starting Reference-KL DPO ({len(enc_items)} triplets, beta={args.beta}, sft_alpha={args.sft_alpha}, lr={args.lr}, budget={args.max_minutes}m)...")
    stopped = False
    for ep in range(1, args.epochs + 1):
        perm = np.random.permutation(len(enc_items))
        optimizer.zero_grad()
        acc_loss, acc_margin, acc_cnt = 0.0, 0.0, 0
        for mb_idx in range(0, len(perm), args.batch_size):
            idxs = perm[mb_idx : mb_idx + args.batch_size]
            batch = [enc_items[j] for j in idxs]
            s_t = pad_batch([b[0] for b in batch], pad_id)
            s_m = (s_t != pad_id).long()
            c_t = pad_batch([b[1] for b in batch], -100)
            r_t = pad_batch([b[2] for b in batch], -100)
            ref_c = torch.tensor([ref_ch_lps[j] for j in idxs], dtype=torch.float32)
            ref_r = torch.tensor([ref_rj_lps[j] for j in idxs], dtype=torch.float32)

            pi_c, nll_c = seq_logprobs(policy, s_t, s_m, c_t)
            pi_r, _ = seq_logprobs(policy, s_t, s_m, r_t)

            # Scale by sequence preference advantage
            logits_diff = args.beta * ((pi_c - ref_c) - (pi_r - ref_r)) * 10.0
            dpo_loss = -F.logsigmoid(logits_diff).mean()
            loss = (dpo_loss + args.sft_alpha * nll_c.mean()) / args.grad_accum
            loss.backward()

            acc_loss += float(loss.item() * args.grad_accum)
            acc_margin += float(((pi_c - ref_c) - (pi_r - ref_r)).mean().item())
            acc_cnt += 1

            if (mb_idx // args.batch_size + 1) % args.grad_accum == 0 or (mb_idx + args.batch_size >= len(perm)):
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt_step += 1
                # Linear warmup (10%) + cosine decay
                warmup = max(1, int(0.1 * total_opt_steps))
                if opt_step <= warmup:
                    lr_now = args.lr * (opt_step / warmup)
                else:
                    prog = min(1.0, (opt_step - warmup) / max(1, total_opt_steps - warmup))
                    lr_now = args.lr * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                optimizer.step()
                optimizer.zero_grad()

                if opt_step % 10 == 0:
                    mins = (time.perf_counter() - t_start) / 60.0
                    print(f"  [DPO ep={ep} step={opt_step}/{total_opt_steps}] loss={acc_loss/max(1,acc_cnt):.4f} | reward_margin={acc_margin/max(1,acc_cnt):+.4f} | lr={lr_now:.2e} | {mins:.1f}m")
                    acc_loss, acc_margin, acc_cnt = 0.0, 0.0, 0

                if (time.perf_counter() - t_start) / 60.0 >= args.max_minutes:
                    print(f"Reached DPO time budget ({args.max_minutes}m) at step {opt_step}.")
                    stopped = True
                    break
        if stopped:
            break

    # Save model + tokenizer + spm files
    policy.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    for fname in ["source.spm", "target.spm", "prune_meta.json"]:
        src_f = Path(args.init_dir) / fname
        if src_f.exists():
            (out_dir / fname).write_bytes(src_f.read_bytes())
    print(f"Saved Phase 3 DPO checkpoint -> {out_dir} in {(time.perf_counter() - t_start)/60.0:.2f}m")


if __name__ == "__main__":
    main()
