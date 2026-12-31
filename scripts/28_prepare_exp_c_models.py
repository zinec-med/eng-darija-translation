#!/usr/bin/env python3
"""Prepare Experiment C architecture variants (4E/4D and 6E/3D) with the EXACT same
14,000 pruned SentencePiece vocabulary as our 4E/2D model for apples-to-apples comparison
and warm-started Experiment D distillation.

Builds:
  1. models/trained/ary_to_en_exp_c_4e4d_init (4 enc / 4 dec, ~37.3 MB INT8):
     Transfers all 4 trained encoder layers + embeddings + trained decoder [0, 1] -> [0, 3]
     from ary_to_en_exp_b_clean, and inserts pretrained opus-mt-ar-en decoder layers [2, 4]
     into middle slots [1, 2] for smooth capacity expansion!
  2. models/trained/ary_to_en_exp_c_6e3d_init (6 enc / 3 dec, ~39.3 MB INT8):
     Transfers trained embeddings + trained encoder [0,1,2,3] -> [0,1,3,5] + trained
     decoder [0,1] -> [0,2], and inserts pretrained opus-mt-ar-en enc [2,4] & dec [2]!
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from transformers import MarianConfig, MarianMTModel

ROOT = Path(__file__).resolve().parent.parent


def load_base_opus_ar_en() -> MarianMTModel:
    # Load Helsinki-NLP/opus-mt-ar-en (cached locally from earlier baseline)
    from huggingface_hub import hf_hub_download
    cfg = MarianConfig.from_pretrained("Helsinki-NLP/opus-mt-ar-en")
    model = MarianMTModel(cfg)
    try:
        st_path = hf_hub_download("Helsinki-NLP/opus-mt-ar-en", "model.safetensors")
        from safetensors.torch import load_file
        sd = load_file(st_path)
    except Exception:
        bin_path = hf_hub_download("Helsinki-NLP/opus-mt-ar-en", "pytorch_model.bin")
        sd = torch.load(bin_path, map_location="cpu", weights_only=False)
    model.load_state_dict(sd, strict=False)
    return model


def build_variant(
    src_4e2d_dir: Path,
    base_6e6d: MarianMTModel,
    out_dir: Path,
    enc_map: list[tuple[str, int]],
    dec_map: list[tuple[str, int]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in [
        "vocab.json", "source.spm", "target.spm", "tokenizer_config.json",
        "generation_config.json", "src_vocab_allowlist.txt", "tgt_vocab_allowlist.txt", "prune_meta.json",
    ]:
        if (src_4e2d_dir / fn).exists():
            shutil.copy2(src_4e2d_dir / fn, out_dir / fn)

    src_m = MarianMTModel.from_pretrained(str(src_4e2d_dir))
    cfg = MarianConfig.from_pretrained(str(src_4e2d_dir))
    cfg.encoder_layers = len(enc_map)
    cfg.decoder_layers = len(dec_map)

    new_m = MarianMTModel(cfg)
    with torch.no_grad():
        new_m.model.shared.weight.copy_(src_m.model.shared.weight)
        new_m.final_logits_bias.copy_(src_m.final_logits_bias)
        new_m.model.encoder.embed_positions.weight.copy_(src_m.model.encoder.embed_positions.weight)
        new_m.model.decoder.embed_positions.weight.copy_(src_m.model.decoder.embed_positions.weight)

        for new_i, (origin, old_i) in enumerate(enc_map):
            donor = src_m.model.encoder.layers[old_i] if origin == "trained" else base_6e6d.model.encoder.layers[old_i]
            new_m.model.encoder.layers[new_i].load_state_dict(donor.state_dict())

        for new_i, (origin, old_i) in enumerate(dec_map):
            donor = src_m.model.decoder.layers[old_i] if origin == "trained" else base_6e6d.model.decoder.layers[old_i]
            new_m.model.decoder.layers[new_i].load_state_dict(donor.state_dict())

    new_m.generation_config = src_m.generation_config
    new_m.save_pretrained(str(out_dir), safe_serialization=True)
    n_params = sum(p.numel() for p in new_m.parameters()) / 1e6
    print(f"Built {out_dir.name}: enc={len(enc_map)}, dec={len(dec_map)}, params={n_params:.2f}M -> {out_dir}")


def main() -> None:
    src_4e2d = ROOT / "models" / "trained" / "ary_to_en_exp_b_clean"
    if not (src_4e2d / "model.safetensors").exists():
        src_4e2d = ROOT / "models" / "trained" / "ary_to_en_v10"
    print(f"Warm-start donor: {src_4e2d}")
    base_6e6d = load_base_opus_ar_en()

    # 1. 4E / 4D (double the decoder depth!)
    build_variant(
        src_4e2d,
        base_6e6d,
        ROOT / "models" / "trained" / "ary_to_en_exp_c_4e4d",
        enc_map=[("trained", 0), ("trained", 1), ("trained", 2), ("trained", 3)],
        dec_map=[("trained", 0), ("base", 2), ("base", 4), ("trained", 1)],
    )

    # 2. 6E / 3D (deeper encoder + 50% deeper decoder!)
    build_variant(
        src_4e2d,
        base_6e6d,
        ROOT / "models" / "trained" / "ary_to_en_exp_c_6e3d",
        enc_map=[("trained", 0), ("trained", 1), ("base", 2), ("trained", 2), ("base", 4), ("trained", 3)],
        dec_map=[("trained", 0), ("base", 2), ("trained", 1)],
    )


if __name__ == "__main__":
    main()
