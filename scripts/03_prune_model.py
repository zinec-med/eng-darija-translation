#!/usr/bin/env python3
"""Weight-preserving vocabulary pruning + Bergamot-style shallow-decoder layer selection
for MarianMT models (EN->ARY from Terjman-Nano-v2.1, ARY->EN from opus-mt-ar-en).

Best practices applied:
  1. Frequency-ranked vocabulary pruning (62,802 -> target_vocab_size, e.g. 14,000)
     keeping all special tokens, single Arabic/Latin characters, digits, and punctuation.
  2. Exact pretrained embedding + final_logits_bias weight slicing (zero random init!).
  3. SentencePiece vocabulary restriction (`vocab_allowlist.txt`) so sp.set_vocabulary()
     segments rare words into kept subwords with ~0% <unk>.
  4. Bergamot / Firefox Translations deep-encoder + shallow-decoder layer selection
     (encoder layers [0,1,3,5], decoder layers [0,5]) -> ~28.7M params (~29 MB INT8).
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

import pyarrow.parquet as pq
import sentencepiece as spm
import torch
from transformers import MarianConfig, MarianMTModel

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"


def is_single_char_piece(piece: str) -> bool:
    clean = piece.lstrip("▁")
    return len(clean) == 1


def prune_marian_model(
    base_hf_dir: Path,
    out_hf_dir: Path,
    direction: str,
    vocab_size: int = 14000,
    enc_layer_indices: List[int] = [0, 1, 3, 5],
    dec_layer_indices: List[int] = [0, 5],
    sample_rows: int = 200000,
) -> Dict:
    out_hf_dir.mkdir(parents=True, exist_ok=True)
    with (base_hf_dir / "vocab.json").open("r", encoding="utf-8") as f:
        old_vocab: Dict[str, int] = json.load(f)
    id_to_piece = {idx: piece for piece, idx in old_vocab.items()}

    sp_src = spm.SentencePieceProcessor(model_file=str(base_hf_dir / "source.spm"))
    sp_tgt = spm.SentencePieceProcessor(model_file=str(base_hf_dir / "target.spm"))

    # Count subword frequencies on our 622k Arabic-script Darija<->English corpus
    tbl = pq.read_table(PROC_DIR / "train_ar.parquet", columns=["en", "ary"])
    en_list = tbl["en"].to_pylist()[:sample_rows]
    ary_list = tbl["ary"].to_pylist()[:sample_rows]

    src_list = en_list if direction == "en_to_ary" else ary_list
    tgt_list = ary_list if direction == "en_to_ary" else en_list

    src_counts: Counter[str] = Counter()
    tgt_counts: Counter[str] = Counter()
    print(f"[{direction}] Counting subword frequencies on {len(src_list):,} parallel pairs...")
    for s in src_list:
        src_counts.update(sp_src.encode(s, out_type=str))
    for t in tgt_list:
        tgt_counts.update(sp_tgt.encode(t, out_type=str))

    # Mandatory tokens: special tokens (0=</s>, 1=<unk>, pad) + all single-char pieces in vocab
    old_cfg = MarianConfig.from_pretrained(str(base_hf_dir))
    old_pad_id = old_cfg.pad_token_id
    pad_piece = id_to_piece.get(old_pad_id, "<pad>")

    mandatory: List[str] = []
    for special in ["</s>", "<unk>"]:
        if special in old_vocab and special not in mandatory:
            mandatory.append(special)

    single_chars = [
        p for p in old_vocab
        if p not in mandatory and p != pad_piece and is_single_char_piece(p)
    ]

    # Allocate remaining budget evenly between top source and top target tokens
    # Reserve 1 slot at the very end for <pad> (Marian convention: pad_token_id = vocab_size - 1)
    budget = vocab_size - 1
    kept_set: Set[str] = set(mandatory)
    kept_ordered: List[str] = list(mandatory)

    # First add top-frequency single chars so character fallback always works
    all_counts = src_counts + tgt_counts
    single_chars.sort(key=lambda p: all_counts.get(p, 0), reverse=True)
    for p in single_chars[:1200]:
        if len(kept_ordered) < budget and p not in kept_set:
            kept_set.add(p)
            kept_ordered.append(p)

    # Interleave top source and top target tokens by frequency
    src_ranked = [p for p, _ in src_counts.most_common() if p in old_vocab and p != pad_piece]
    tgt_ranked = [p for p, _ in tgt_counts.most_common() if p in old_vocab and p != pad_piece]

    i = j = 0
    while len(kept_ordered) < budget and (i < len(src_ranked) or j < len(tgt_ranked)):
        if i < len(src_ranked):
            p = src_ranked[i]
            i += 1
            if p not in kept_set:
                kept_set.add(p)
                kept_ordered.append(p)
                if len(kept_ordered) >= budget:
                    break
        if j < len(tgt_ranked):
            p = tgt_ranked[j]
            j += 1
            if p not in kept_set:
                kept_set.add(p)
                kept_ordered.append(p)

    # Append <pad> at the end
    kept_ordered.append(pad_piece)
    new_vocab_size = len(kept_ordered)
    new_vocab = {p: idx for idx, p in enumerate(kept_ordered)}
    old_indices = torch.tensor([old_vocab[p] for p in kept_ordered], dtype=torch.long)

    # Compute token occurrence coverage
    src_total = sum(src_counts.values())
    tgt_total = sum(tgt_counts.values())
    src_cov = sum(c for p, c in src_counts.items() if p in kept_set) / max(src_total, 1)
    tgt_cov = sum(c for p, c in tgt_counts.items() if p in kept_set) / max(tgt_total, 1)
    print(
        f"[{direction}] Pruned vocab: {len(old_vocab):,} -> {new_vocab_size:,} "
        f"(src token coverage: {src_cov*100:.2f}%, tgt token coverage: {tgt_cov*100:.2f}%)"
    )

    # Load base model and slice weights
    print(f"[{direction}] Loading base model from {base_hf_dir}...")
    model = MarianMTModel.from_pretrained(str(base_hf_dir))

    # 1. Slice shared embeddings + lm_head + final_logits_bias
    with torch.no_grad():
        new_emb_weight = model.model.shared.weight[old_indices].clone()
        new_bias = model.final_logits_bias[:, old_indices].clone()

        new_cfg = MarianConfig.from_pretrained(str(base_hf_dir))
        new_cfg.vocab_size = new_vocab_size
        new_cfg.decoder_vocab_size = new_vocab_size
        new_cfg.pad_token_id = new_vocab_size - 1
        new_cfg.decoder_start_token_id = new_vocab_size - 1
        new_cfg.eos_token_id = new_vocab["</s>"]
        new_cfg.forced_eos_token_id = new_vocab["</s>"]
        new_cfg.encoder_layers = len(enc_layer_indices)
        new_cfg.decoder_layers = len(dec_layer_indices)

        pruned_model = MarianMTModel(new_cfg)
        # Copy embeddings & bias
        pruned_model.model.shared.weight.copy_(new_emb_weight)
        pruned_model.final_logits_bias.copy_(new_bias)

        # Copy selected encoder layers
        for new_i, old_i in enumerate(enc_layer_indices):
            pruned_model.model.encoder.layers[new_i].load_state_dict(
                model.model.encoder.layers[old_i].state_dict()
            )
        # Copy selected decoder layers
        for new_i, old_i in enumerate(dec_layer_indices):
            pruned_model.model.decoder.layers[new_i].load_state_dict(
                model.model.decoder.layers[old_i].state_dict()
            )
        pruned_model.tie_weights()

    params_m = sum(p.numel() for p in pruned_model.parameters()) / 1e6
    print(f"[{direction}] Pruned model params: {params_m:.2f}M (enc={enc_layer_indices}, dec={dec_layer_indices})")

    # Save pruned model + tokenizer + allowlists
    pruned_model.save_pretrained(str(out_hf_dir), safe_serialization=True)
    with (out_hf_dir / "vocab.json").open("w", encoding="utf-8") as f:
        json.dump(new_vocab, f, ensure_ascii=False, indent=2)

    # Prune source.spm and target.spm natively via SentencePiece ModelProto (Unigram LM)
    from sentencepiece import sentencepiece_model_pb2 as sp_pb2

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

    n_src_sp = prune_spm_file(base_hf_dir / "source.spm", out_hf_dir / "source.spm", kept_set)
    n_tgt_sp = prune_spm_file(base_hf_dir / "target.spm", out_hf_dir / "target.spm", kept_set)
    print(f"[{direction}] Pruned SPM files: source.spm={n_src_sp:,} pieces, target.spm={n_tgt_sp:,} pieces")

    for fn in ["tokenizer_config.json", "generation_config.json"]:
        if (base_hf_dir / fn).exists():
            shutil.copy2(base_hf_dir / fn, out_hf_dir / fn)

    # Update generation_config.json pad/decoder_start_token_id if present
    gen_cfg_path = out_hf_dir / "generation_config.json"
    if gen_cfg_path.exists():
        with gen_cfg_path.open("r", encoding="utf-8") as f:
            gcfg = json.load(f)
        gcfg["pad_token_id"] = new_vocab_size - 1
        gcfg["decoder_start_token_id"] = new_vocab_size - 1
        gcfg["eos_token_id"] = new_vocab["</s>"]
        gcfg["forced_eos_token_id"] = new_vocab["</s>"]
        if "bad_words_ids" in gcfg:
            gcfg["bad_words_ids"] = [[new_vocab_size - 1]]
        with gen_cfg_path.open("w", encoding="utf-8") as f:
            json.dump(gcfg, f, indent=2)

    meta = {
        "direction": direction,
        "base_dir": str(base_hf_dir),
        "old_vocab_size": len(old_vocab),
        "new_vocab_size": new_vocab_size,
        "enc_layers": enc_layer_indices,
        "dec_layers": dec_layer_indices,
        "params_millions": round(params_m, 2),
        "src_token_coverage": round(src_cov, 4),
        "tgt_token_coverage": round(tgt_cov, 4),
    }
    with (out_hf_dir / "prune_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab_size", type=int, default=14000)
    args = parser.parse_args()

    # 1. EN -> ARY (based on Terjman-Nano-v2.1, 4-enc / 2-dec, 14k vocab -> ~28.7M params / ~29 MB INT8)
    prune_marian_model(
        base_hf_dir=ROOT / "models/baselines/abdeljalilELmajjodi__Terjman-Nano-v2.1/hf",
        out_hf_dir=ROOT / "models/pruned/en_to_ary_init",
        direction="en_to_ary",
        vocab_size=args.vocab_size,
        enc_layer_indices=[0, 1, 3, 5],
        dec_layer_indices=[0, 5],
    )

    # 2. ARY -> EN (based on Helsinki-NLP/opus-mt-ar-en, 4-enc / 2-dec, 14k vocab -> ~28.7M params / ~29 MB INT8)
    prune_marian_model(
        base_hf_dir=ROOT / "models/baselines/Helsinki-NLP__opus-mt-ar-en/hf_safe",
        out_hf_dir=ROOT / "models/pruned/ary_to_en_init",
        direction="ary_to_en",
        vocab_size=args.vocab_size,
        enc_layer_indices=[0, 1, 3, 5],
        dec_layer_indices=[0, 5],
    )


if __name__ == "__main__":
    main()
