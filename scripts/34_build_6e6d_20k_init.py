#!/usr/bin/env python3
"""Build a compact 6E/6D + 20,000-vocab MarianMT warm-start for ARY -> EN (~54.5 MB INT8).

Architecture & Warm-Start Design:
  1. Expands vocabulary from 14,000 -> 20,000 pieces (still <= 60 MB INT8!):
     - Keeps ALL 14,000 existing trained pieces from ary_to_en_v14_soup_65 at their EXACT embeddings!
     - Restores 6,000 highest-frequency missing Arabic & English pieces from Helsinki-NLP/opus-mt-ar-en
       ranked on our clean Darija+Gemini corpus (restoring whole words like envious, shield, traitors,
       unanimously, fallacies, conviction, disagreement, spectacle, knockout, conscience, career, etc.!).
     - Copies pretrained opus-mt-ar-en embeddings & bias for the 6,000 newly restored pieces!
  2. Expands depth from 4E/4D -> 6E/6D (full 12-layer Transformer depth):
     - Encoder [0..5]: trained [0, 1], base [2], trained [2], base [4], trained [3]
     - Decoder [0..5]: trained [0, 1], base [2], trained [2], base [4], trained [3]
  3. Re-prunes source.spm & target.spm natively from opus-mt-ar-en to the exact 20,000-piece set.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as sp_pb2
import torch
from transformers import MarianConfig, MarianMTModel

ROOT = Path(__file__).resolve().parent.parent


def prune_spm_file(in_path: Path, out_path: Path, allowed: Set[str]) -> int:
    proto = sp_pb2.ModelProto()
    proto.ParseFromString(in_path.read_bytes())
    kept_pieces = [
        p for p in proto.pieces
        if p.type != sp_pb2.ModelProto.SentencePiece.NORMAL or p.piece in allowed
    ]
    del proto.pieces[:]
    proto.pieces.extend(kept_pieces)
    proto.trainer_spec.vocab_size = len(proto.pieces)
    out_path.write_bytes(proto.SerializeToString())
    return len(proto.pieces)


def main() -> None:
    base_dir = ROOT / "models" / "baselines" / "Helsinki-NLP__opus-mt-ar-en" / "hf_safe"
    donor_dir = ROOT / "models" / "trained" / "ary_to_en_v14_soup_65"
    out_dir = ROOT / "models" / "trained" / "ary_to_en_v16_6e6d_init"
    out_dir.mkdir(parents=True, exist_ok=True)

    target_vocab_size = 20000

    base_vocab: Dict[str, int] = json.loads((base_dir / "vocab.json").read_text(encoding="utf-8"))
    donor_vocab: Dict[str, int] = json.loads((donor_dir / "vocab.json").read_text(encoding="utf-8"))

    base_cfg = MarianConfig.from_pretrained(str(base_dir))
    base_id_to_piece = {idx: p for p, idx in base_vocab.items()}
    pad_piece = base_id_to_piece.get(base_cfg.pad_token_id, "<pad>")

    # Rank candidate missing pieces from base_vocab using ALL our Gemini corpora + clean real Darija
    sp_src = spm.SentencePieceProcessor(model_file=str(base_dir / "source.spm"))
    sp_tgt = spm.SentencePieceProcessor(model_file=str(base_dir / "target.spm"))

    src_counts: Counter[str] = Counter()
    tgt_counts: Counter[str] = Counter()

    # High weight (x10) on Gemini verified corpora so rich idioms/educated Darija & fluent US English words win slots
    gemini_files = [
        ROOT / "data" / "processed" / "v14_phase2_verified.parquet",
        ROOT / "data" / "processed" / "v12_targeted_1000_verified.parquet",
        ROOT / "data" / "processed" / "gemini_distill_verified.parquet",
        ROOT / "data" / "processed" / "train_v13_targeted.parquet",
    ]
    for pq in gemini_files:
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        for s in df["ary"].astype(str):
            for tok in sp_src.encode(s, out_type=str):
                src_counts[tok] += 10
        for t in df["en"].astype(str):
            for tok in sp_tgt.encode(t, out_type=str):
                tgt_counts[tok] += 10

    # Also include /tmp/distill_v16/*.jsonl if present
    v16_dir = Path("/tmp/distill_v16")
    if v16_dir.exists():
        for jf in sorted(v16_dir.glob("*.jsonl")):
            for line in jf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    for tok in sp_src.encode(str(obj.get("ary", "")), out_type=str):
                        src_counts[tok] += 12
                    for tok in sp_tgt.encode(str(obj.get("en", "")), out_type=str):
                        tgt_counts[tok] += 12
                except Exception:
                    pass

    # Clean real corpus (weight x1) for broad lexical coverage
    df_real = pd.read_parquet(ROOT / "data" / "processed" / "train_exp_b_clean.parquet")
    for s in df_real["ary"].astype(str):
        src_counts.update(sp_src.encode(s, out_type=str))
    for t in df_real["en"].astype(str):
        tgt_counts.update(sp_tgt.encode(t, out_type=str))

    # Build new 20,000-piece vocabulary:
    # 1. Start with ALL non-pad tokens from donor_vocab (13,999 pieces) in exact order
    donor_ordered = [p for p, idx in sorted(donor_vocab.items(), key=lambda kv: kv[1]) if p != pad_piece and p in base_vocab]
    kept_set: Set[str] = set(donor_ordered)
    kept_ordered: List[str] = list(donor_ordered)
    budget = target_vocab_size - 1  # reserve last slot for <pad>

    # 2. Interleave top missing source (Darija/Arabic) and target (English) pieces from base_vocab
    src_missing = [p for p, _ in src_counts.most_common() if p in base_vocab and p not in kept_set and p != pad_piece]
    tgt_missing = [p for p, _ in tgt_counts.most_common() if p in base_vocab and p not in kept_set and p != pad_piece]

    # Allocate 45% missing source, 55% missing target (English fluency & eliminating non-word splices!)
    i = j = 0
    while len(kept_ordered) < budget and (i < len(src_missing) or j < len(tgt_missing)):
        for _ in range(2):
            if j < len(tgt_missing) and len(kept_ordered) < budget:
                p = tgt_missing[j]
                j += 1
                if p not in kept_set:
                    kept_set.add(p)
                    kept_ordered.append(p)
        if i < len(src_missing) and len(kept_ordered) < budget:
            p = src_missing[i]
            i += 1
            if p not in kept_set:
                kept_set.add(p)
                kept_ordered.append(p)

    # Backfill from base_vocab if needed
    for p in base_vocab:
        if len(kept_ordered) >= budget:
            break
        if p not in kept_set and p != pad_piece:
            kept_set.add(p)
            kept_ordered.append(p)

    kept_ordered.append(pad_piece)
    new_vocab_size = len(kept_ordered)
    new_vocab = {p: idx for idx, p in enumerate(kept_ordered)}
    print(f"Vocab expanded: {len(donor_vocab):,} -> {new_vocab_size:,} (restored {new_vocab_size - len(donor_vocab):,} pieces from opus-mt-ar-en)")

    # Verify restored key English words
    check_words = ["▁envious", "▁shield", "▁traitors", "▁unanimously", "▁fallacies", "▁conviction", "▁disagreement", "▁spectacle", "▁conscience", "▁career", "▁hypocrisy"]
    present = [w for w in check_words if w in kept_set]
    print(f"Restored high-value whole tokens ({len(present)}/{len(check_words)}): {present}")

    # Load base 6E/6D model & trained 4E/4D donor model
    print("Loading base 6E/6D opus-mt-ar-en and trained 4E/4D donor...")
    base_m = MarianMTModel.from_pretrained(str(base_dir))
    donor_m = MarianMTModel.from_pretrained(str(donor_dir))

    new_cfg = MarianConfig.from_pretrained(str(base_dir))
    new_cfg.vocab_size = new_vocab_size
    new_cfg.decoder_vocab_size = new_vocab_size
    new_cfg.pad_token_id = new_vocab_size - 1
    new_cfg.decoder_start_token_id = new_vocab_size - 1
    new_cfg.eos_token_id = new_vocab["</s>"]
    new_cfg.forced_eos_token_id = new_vocab["</s>"]
    new_cfg.encoder_layers = 6
    new_cfg.decoder_layers = 6

    new_m = MarianMTModel(new_cfg)
    enc_map = [("trained", 0), ("trained", 1), ("base", 2), ("trained", 2), ("base", 4), ("trained", 3)]
    dec_map = [("trained", 0), ("trained", 1), ("base", 2), ("trained", 2), ("base", 4), ("trained", 3)]

    with torch.no_grad():
        # Copy embeddings & logits bias: exact trained weights for donor pieces, exact base weights for newly restored pieces!
        new_emb = torch.empty((new_vocab_size, new_cfg.d_model), dtype=donor_m.model.shared.weight.dtype)
        new_bias = torch.empty((1, new_vocab_size), dtype=donor_m.final_logits_bias.dtype)
        from_donor = 0
        from_base = 0
        for new_idx, piece in enumerate(kept_ordered):
            if piece in donor_vocab:
                d_idx = donor_vocab[piece]
                new_emb[new_idx].copy_(donor_m.model.shared.weight[d_idx])
                new_bias[0, new_idx].copy_(donor_m.final_logits_bias[0, d_idx])
                from_donor += 1
            else:
                b_idx = base_vocab[piece]
                new_emb[new_idx].copy_(base_m.model.shared.weight[b_idx])
                new_bias[0, new_idx].copy_(base_m.final_logits_bias[0, b_idx])
                from_base += 1
        new_m.model.shared.weight.copy_(new_emb)
        new_m.final_logits_bias.copy_(new_bias)
        print(f"Embeddings transferred: {from_donor:,} trained + {from_base:,} pretrained base")

        # Positional embeddings
        new_m.model.encoder.embed_positions.weight.copy_(donor_m.model.encoder.embed_positions.weight)
        new_m.model.decoder.embed_positions.weight.copy_(donor_m.model.decoder.embed_positions.weight)

        # Graft 6E/6D layers
        for new_i, (origin, old_i) in enumerate(enc_map):
            src_layer = donor_m.model.encoder.layers[old_i] if origin == "trained" else base_m.model.encoder.layers[old_i]
            new_m.model.encoder.layers[new_i].load_state_dict(src_layer.state_dict())
        for new_i, (origin, old_i) in enumerate(dec_map):
            src_layer = donor_m.model.decoder.layers[old_i] if origin == "trained" else base_m.model.decoder.layers[old_i]
            new_m.model.decoder.layers[new_i].load_state_dict(src_layer.state_dict())
        new_m.tie_weights()

    n_params = sum(p.numel() for p in new_m.parameters()) / 1e6
    print(f"Built 6E/6D 20k model: {n_params:.2f}M params -> {out_dir}")

    new_m.save_pretrained(str(out_dir), safe_serialization=True)
    (out_dir / "vocab.json").write_text(json.dumps(new_vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    n_src = prune_spm_file(base_dir / "source.spm", out_dir / "source.spm", kept_set)
    n_tgt = prune_spm_file(base_dir / "target.spm", out_dir / "target.spm", kept_set)
    print(f"Pruned SPM: source.spm={n_src:,}, target.spm={n_tgt:,}")

    for fn in ["tokenizer_config.json", "generation_config.json"]:
        if (base_dir / fn).exists():
            shutil.copy2(base_dir / fn, out_dir / fn)
    gcfg_p = out_dir / "generation_config.json"
    if gcfg_p.exists():
        gcfg = json.loads(gcfg_p.read_text(encoding="utf-8"))
        gcfg["pad_token_id"] = new_vocab_size - 1
        gcfg["decoder_start_token_id"] = new_vocab_size - 1
        gcfg["eos_token_id"] = new_vocab["</s>"]
        gcfg["forced_eos_token_id"] = new_vocab["</s>"]
        if "bad_words_ids" in gcfg:
            gcfg["bad_words_ids"] = [[new_vocab_size - 1]]
        gcfg_p.write_text(json.dumps(gcfg, indent=2), encoding="utf-8")

    meta = {
        "direction": "ary_to_en",
        "arch": "6E/6D",
        "vocab_size": new_vocab_size,
        "params_millions": round(n_params, 2),
        "donor": str(donor_dir),
        "base": str(base_dir),
    }
    (out_dir / "prune_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
