#!/usr/bin/env python3
"""Download, clean, filter, deduplicate, and split Moroccan Darija <-> English (US)
parallel corpora and gold-standard evaluation benchmarks (FLORES+, MADAR, DoDA).

Implements NMT data-curation best practices (OpusFilter / WMT / Bergamot):
  - Multi-source aggregation (>1.2M raw parallel pairs)
  - Unicode NFC + Moroccan Darija / English normalization
  - Length-ratio & script-purity filtering
  - Exact + case-insensitive deduplication
  - Strict zero-leakage decontamination against gold benchmarks & held-out splits
  - Separate pools for Arabic-script Darija (bidirectional) and Arabizi (ARY->EN)
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from tqdm import tqdm

# Add src/ to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sllm_translator.normalizer import normalize_darija, normalize_english

DATA_DIR = ROOT / "data"
RAW_CACHE = DATA_DIR / "hf_cache"
OUT_DIR = DATA_DIR / "processed"
BENCH_DIR = DATA_DIR / "benchmarks"

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_RE = re.compile(r"[a-zA-Z]")
_URL_ONLY_RE = re.compile(r"^https?://\S+$")


def ratio_chars(text: str, regex: re.Pattern[str]) -> float:
    no_space = text.replace(" ", "")
    if not no_space:
        return 0.0
    return len(regex.findall(no_space)) / len(no_space)


def is_valid_en(text: str) -> bool:
    if not text or len(text) < 2 or len(text) > 450:
        return False
    if _URL_ONLY_RE.match(text):
        return False
    lat = ratio_chars(text, _LATIN_RE)
    ar = ratio_chars(text, _ARABIC_RE)
    return lat >= 0.45 and ar < 0.15


def is_valid_ary_arabic(text: str) -> bool:
    if not text or len(text) < 2 or len(text) > 450:
        return False
    if _URL_ONLY_RE.match(text):
        return False
    ar = ratio_chars(text, _ARABIC_RE)
    lat = ratio_chars(text, _LATIN_RE)
    return ar >= 0.45 and lat < 0.20


def length_ratio_ok(src: str, tgt: str) -> bool:
    l1, l2 = max(len(src), 1), max(len(tgt), 1)
    r = l1 / l2
    return 0.25 <= r <= 4.0


def norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def extract_darijabench() -> Tuple[Dict[str, List[Dict[str, str]]], Set[str]]:
    """Extract gold EN<->ARY (Arabic script) benchmarks from MBZUAI-Paris/DarijaBench."""
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    benchmarks: Dict[str, List[Dict[str, str]]] = {}
    blocked_keys: Set[str] = set()

    for split_name in ["flores_plus", "madar", "doda"]:
        print(f"[Benchmark] Loading MBZUAI-Paris/DarijaBench ({split_name})...")
        try:
            ds = load_dataset("MBZUAI-Paris/DarijaBench", split=split_name, cache_dir=str(RAW_CACHE))
        except Exception as e:
            print(f"  WARN: Could not load {split_name}: {e}")
            continue

        en_to_ary: List[Dict[str, str]] = []
        ary_to_en: List[Dict[str, str]] = []

        for row in ds:
            direction = (row.get("direction") or "").lower()
            msgs = row.get("messages") or []
            if len(msgs) < 2:
                continue
            user_text = msgs[0].get("content", "")
            asst_text = msgs[1].get("content", "")
            src_raw = user_text.split("\n", 1)[1].strip() if "\n" in user_text else user_text.strip()
            tgt_raw = asst_text.strip()

            if direction in ("en_dr", "eng_ary", "en_ary"):
                en = normalize_english(src_raw)
                ary = normalize_darija(tgt_raw)
                if en and ary and is_valid_en(en) and is_valid_ary_arabic(ary):
                    en_to_ary.append({"en": en, "ary": ary, "source": f"darijabench_{split_name}"})
                    blocked_keys.add(norm_key(en))
                    blocked_keys.add(norm_key(ary))
            elif direction in ("dr_en", "ary_eng", "ary_en"):
                ary = normalize_darija(src_raw)
                en = normalize_english(tgt_raw)
                if en and ary and is_valid_en(en) and is_valid_ary_arabic(ary):
                    ary_to_en.append({"ary": ary, "en": en, "source": f"darijabench_{split_name}"})
                    blocked_keys.add(norm_key(en))
                    blocked_keys.add(norm_key(ary))

        if en_to_ary:
            benchmarks[f"{split_name}_en_ary"] = en_to_ary
            out_path = BENCH_DIR / f"{split_name}_en_ary.jsonl"
            with out_path.open("w", encoding="utf-8") as f:
                for item in en_to_ary:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"  Saved {len(en_to_ary)} pairs -> {out_path.name}")

        if ary_to_en:
            benchmarks[f"{split_name}_ary_en"] = ary_to_en
            out_path = BENCH_DIR / f"{split_name}_ary_en.jsonl"
            with out_path.open("w", encoding="utf-8") as f:
                for item in ary_to_en:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"  Saved {len(ary_to_en)} pairs -> {out_path.name}")

    return benchmarks, blocked_keys


def collect_parallel_pairs(blocked_keys: Set[str]) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    """Collect, clean, filter, and deduplicate strictly Arabic-script Darija<->English pairs."""
    arabic_pairs: List[Dict[str, str]] = []
    seen_ar: Set[bytes] = set()
    stats: Counter[str] = Counter()

    def add_ar_pair(en_raw: Optional[str], ary_raw: Optional[str], src_tag: str, quality: int = 2) -> None:
        if not en_raw or not ary_raw:
            return
        en = normalize_english(str(en_raw))
        ary = normalize_darija(str(ary_raw))
        if not is_valid_en(en) or not is_valid_ary_arabic(ary):
            stats["filtered_script_or_len"] += 1
            return
        if not length_ratio_ok(en, ary):
            stats["filtered_ratio"] += 1
            return
        if norm_key(en) == norm_key(ary):
            stats["filtered_identical"] += 1
            return
        if norm_key(en) in blocked_keys or norm_key(ary) in blocked_keys:
            stats["filtered_benchmark_leak"] += 1
            return
        h = hashlib.blake2b(f"{norm_key(en)}|||{norm_key(ary)}".encode("utf-8"), digest_size=12).digest()
        if h in seen_ar:
            stats["filtered_dup_ar"] += 1
            return
        seen_ar.add(h)
        arabic_pairs.append({"en": en, "ary": ary, "source": src_tag, "quality": quality})
        stats[f"kept_ar_{src_tag}"] += 1

    # 1. atlasia/darija-english-combined (~1.04M rows) - fast Arrow columnar read
    print("[1/4] Loading atlasia/darija-english-combined...")
    ds1 = load_dataset("atlasia/darija-english-combined", split="train", cache_dir=str(RAW_CACHE))
    tbl1 = ds1.data.table
    en_col = tbl1["english"].to_pylist()
    ar_col = tbl1["darija"].to_pylist()
    src_col = tbl1["source"].to_pylist()
    for en_v, ar_v, s_v in tqdm(zip(en_col, ar_col, src_col), total=len(en_col), desc="atlasia/combined"):
        src_sub = str(s_v or "atlasia_combined")
        q = 3 if any(k in src_sub.lower() for k in ("doda", "stories", "human", "curated", "opus_books")) else 2
        add_ar_pair(en_v, ar_v, f"combined:{src_sub[:35]}", quality=q)
    del tbl1, en_col, ar_col, src_col, ds1

    # 2. imomayiz/darija-english (~88k rows with Arabic script Darija)
    print("[2/4] Loading imomayiz/darija-english...")
    try:
        ds2 = load_dataset("imomayiz/darija-english", "sentences", split="sentences", cache_dir=str(RAW_CACHE))
        tbl2 = ds2.data.table
        for en_v, ar_v in tqdm(
            zip(tbl2["eng"].to_pylist(), tbl2["darija_ar"].to_pylist()),
            total=len(ds2),
            desc="imomayiz/darija-english",
        ):
            add_ar_pair(en_v, ar_v, "imomayiz_doda", quality=3)
        del tbl2, ds2
    except Exception as e:
        print(f"  WARN: imomayiz/darija-english failed: {e}")

    # 3. atlasia/darija_english (doda, comments, stories, web_data - Arabic script only)
    print("[3/4] Loading atlasia/darija_english...")
    for cfg in ["doda", "comments", "stories", "web_data"]:
        try:
            ds3 = load_dataset("atlasia/darija_english", cfg, split="train", cache_dir=str(RAW_CACHE))
            cols = set(ds3.column_names)
            en_k = "en" if "en" in cols else "english"
            ar_k = "darija_ar" if "darija_ar" in cols else "darija"
            tbl3 = ds3.data.table
            for en_v, ar_v in zip(tbl3[en_k].to_pylist(), tbl3[ar_k].to_pylist()):
                add_ar_pair(en_v, ar_v, f"atlasia_{cfg}", quality=3)
        except Exception as e:
            print(f"  WARN: atlasia/darija_english ({cfg}) failed: {e}")

    # 4. AnasAber/DoDA_sentences_darija_english (~45k)
    print("[4/4] Loading AnasAber/DoDA_sentences_darija_english...")
    try:
        ds4 = load_dataset("AnasAber/DoDA_sentences_darija_english", split="train", cache_dir=str(RAW_CACHE))
        cols = set(ds4.column_names)
        en_k = "en" if "en" in cols else ("english" if "english" in cols else "eng")
        ar_k = "darija_ar" if "darija_ar" in cols else ("darija" if "darija" in cols else "ar")
        tbl4 = ds4.data.table
        for en_v, ar_v in tqdm(
            zip(tbl4[en_k].to_pylist(), tbl4[ar_k].to_pylist()),
            total=len(ds4),
            desc="AnasAber/DoDA",
        ):
            add_ar_pair(en_v, ar_v, "anasaber_doda", quality=3)
    except Exception as e:
        print(f"  WARN: AnasAber/DoDA failed: {e}")

    return arabic_pairs, dict(stats)


def save_parquet(rows: List[Dict], path: Path) -> None:
    if not rows:
        return
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path, compression="zstd")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_CACHE.mkdir(parents=True, exist_ok=True)

    benchmarks, blocked_keys = extract_darijabench()
    print(f"Total benchmark-blocked unique sentences (for zero-leakage): {len(blocked_keys)}")

    arabic_pairs, stats = collect_parallel_pairs(blocked_keys)
    print(f"\nCollected {len(arabic_pairs):,} clean unique Arabic-script Darija<->English pairs")

    # Deterministic shuffle & split: 4,000 val + 4,000 held-out test + rest train
    rng = random.Random(42)
    rng.shuffle(arabic_pairs)
    val_size = min(4000, len(arabic_pairs) // 20)
    test_size = min(4000, len(arabic_pairs) // 20)

    val_ar = arabic_pairs[:val_size]
    test_ar = arabic_pairs[val_size : val_size + test_size]
    train_ar = arabic_pairs[val_size + test_size :]

    save_parquet(train_ar, OUT_DIR / "train_ar.parquet")
    save_parquet(val_ar, OUT_DIR / "val_ar.parquet")
    save_parquet(test_ar, OUT_DIR / "test_ar.parquet")

    summary = {
        "script_policy": "strict_arabic_script_darija_only",
        "total_clean_arabic_pairs": len(arabic_pairs),
        "train_ar": len(train_ar),
        "val_ar": len(val_ar),
        "test_ar": len(test_ar),
        "benchmarks": {k: len(v) for k, v in benchmarks.items()},
        "source_and_filter_stats": stats,
    }
    with (OUT_DIR / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== DATASET SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "source_and_filter_stats"}, indent=2))
    print(f"Saved processed data to {OUT_DIR}")


if __name__ == "__main__":
    main()
