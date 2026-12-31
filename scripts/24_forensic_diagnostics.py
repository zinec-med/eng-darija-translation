#!/usr/bin/env python3
"""5-point forensic diagnostic of our sllm_translator architecture, tokenizer, corpus,
and specific failure cases (Test 3 & Test 14 from Extreme Benchmark V2).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sllm_translator.normalizer import normalize_darija


def main() -> None:
    print("=== 1. ARCHITECTURE & PARAMETER BUDGET ===")
    for d in ("en_to_ary", "ary_to_en"):
        cfg = json.loads((ROOT / "models" / "trained" / d / "config.json").read_text())
        meta_p = ROOT / "models" / "release" / d / "prune_meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        rel_mb = sum(f.stat().st_size for f in (ROOT / "models" / "release" / d).rglob("*") if f.is_file()) / (1024 * 1024)
        print(
            f"  [{d}] {cfg['architectures'][0]} | enc={cfg['encoder_layers']} dec={cfg['decoder_layers']} | "
            f"d_model={cfg['d_model']} ffn={cfg['encoder_ffn_dim']} heads={cfg['encoder_attention_heads']} | "
            f"vocab={cfg['vocab_size']} | max_pos={cfg['max_position_embeddings']} | INT8={rel_mb:.2f} MB"
        )
        print(f"    base={meta.get('base_model', 'N/A')} | pruned_from={meta.get('old_vocab_size')}->{meta.get('new_vocab_size')}")

    print("\n=== 2. TOKENIZER FRAGMENTATION ON TEST 3 & HALLUCINATION WORDS ===")
    sp_s = spm.SentencePieceProcessor(model_file=str(ROOT / "models/release/ary_to_en/source.spm"))
    sp_t = spm.SentencePieceProcessor(model_file=str(ROOT / "models/release/ary_to_en/target.spm"))
    vocab = json.loads((ROOT / "models/trained/ary_to_en_v10/vocab.json").read_text())
    unk_id = vocab["<unk>"]

    t3 = "ماشي اللي ضحك معاك كان فرحان ليك، وماشي اللي سكت عليك كان ضدك، حيث كاين اللي كيبين ليك المحبة غير باش يعرف منين يدخل ليك، وكاين اللي كيبعد عليك حيث ما بغاش يزيد يوجعك."
    n3 = normalize_darija(t3)
    p3 = sp_s.encode(n3, out_type=str)
    u3 = [p for p in p3 if vocab.get(p, unk_id) == unk_id]
    print(f"  TEST 3: words={len(n3.split())}, pieces={len(p3)} ({len(p3)/len(n3.split()):.2f} pcs/word), UNKs={len(u3)}")
    print(f"  TEST 3 pieces: {p3}")

    print("\n  Key Darija words (V2 failures):")
    for w in ["ضحك", "فرحان", "مقتانع", "بعضياتهم", "ضمانة", "عابرة", "أخطاء", "تضرني", "كيمحيش", "وجعاتك", "كيخلطو", "مصر", "الرواية", "الوفا", "المراية"]:
        pcs = sp_s.encode(w, out_type=str)
        print(f"    {w:12s} -> {pcs} ({len(pcs)} pcs)")

    print("\n  Target English vocab check (basic words vs hallucinations):")
    for ew in ["tragicomic", "assassin", "temporary", "passing", "convinced", "guarantee", "loyalty", "mirror", "victim", "laugh", "laughed", "happy", "silent", "distance", "hurt", "consequence", "intent", "erase", "apology"]:
        pcs = sp_t.encode(ew, out_type=str)
        print(f"    {ew:14s} -> {pcs}")

    print("\n=== 3. TRAINING CORPUS (train_ar.parquet) QUALITY & DIRECTION AUDIT ===")
    tbl = pq.read_table(ROOT / "data/processed/train_ar.parquet", columns=["en", "ary", "source"])
    ens, arys, srcs = tbl["en"].to_pylist(), tbl["ary"].to_pylist(), tbl["source"].to_pylist()
    sc = Counter(srcs)
    print(f"  Total train_ar pairs: {len(arys):,}")
    for k, v in sc.most_common():
        print(f"    {k:55s}: {v:7,} ({100*v/len(arys):5.1f}%)")

    # Direction swap & Darija marker vs MSA check across full 50k sample
    n_check = 50000
    swapped = 0
    french_en = 0
    darija_re = re.compile(r"\b(ديال|بزاف|واش|شنو|علاش|حيت|حيث|باش|مزيان|دابا|غادي|كاين|ماشي|غدا|البارح|ولكن|بلي|فاش|ملي|شكون|عندي|ديالي|ديالك|بغيت)\b|(?:\bك[ينت])")
    has_darija = 0
    word_pieces_total = 0
    words_total = 0
    for a, e in zip(arys[:n_check], ens[:n_check]):
        ar_in_e = len(re.findall(r"[\u0600-\u06FF]", e))
        lat_in_e = len(re.findall(r"[a-zA-Z]", e))
        if ar_in_e > lat_in_e:
            swapped += 1
        el = " " + e.lower() + " "
        if any(fw in el for fw in (" que ", " dit-il", " dans ", " avec ", " pour ", " est-ce ", " c'est ", " pas ")):
            french_en += 1
        if darija_re.search(a):
            has_darija += 1
        if words_total < 50000:
            ws = a.split()
            words_total += len(ws)
            word_pieces_total += len(sp_s.encode(a, out_type=str))

    print(f"\n  Audit (n={n_check:,}):")
    print(f"    Direction swapped (Arabic in EN): {swapped} ({100*swapped/n_check:.3f}%)")
    print(f"    French text leaking in EN target: {french_en} ({100*french_en/n_check:.2f}%)")
    print(f"    Explicit Darija morphology/markers: {has_darija:,}/{n_check:,} ({100*has_darija/n_check:.1f}%)")
    print(f"    Avg source subword fragmentation: {word_pieces_total/max(words_total,1):.2f} pieces/word")

    # Check how often V2 key Darija words appear in train_ar.parquet!
    print("\n=== 4. VOCABULARY FREQUENCY IN 622K train_ar.parquet ===")
    check_words = ["مقتانع", "بعضياتهم", "ضمانة", "عابرة", "كيمحيش", "وجعاتك", "كيخلطو", "الوفا", "المراية", "بالوجهين", "بسكاتو", "قاصد", "ضحك معاك", "فرحان ليك", "سكت عليك"]
    counts = {w: 0 for w in check_words}
    for a in arys:
        for w in check_words:
            if w in a:
                counts[w] += 1
    for w, c in counts.items():
        print(f"    {w:14s}: {c:6,} occurrences in 622k train_ar")


if __name__ == "__main__":
    main()
