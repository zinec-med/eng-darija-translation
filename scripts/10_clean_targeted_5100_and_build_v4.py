#!/usr/bin/env python3
"""Clean, normalize, grammar-polish, and decontaminate the uploaded 5,100-row targeted
Moroccan Darija -> English dataset, and blend it with natural multi-clause Darija pairs
to build the v4 training curriculum (data/processed/train_v4_targeted.parquet).

Cleaning rules applied:
  1. Strict Arabic-script Darija normalization & US English normalization.
  2. Resolve slash alternatives ("broke down / got delayed." -> "broke down.").
  3. Strip parenthetical meta-glosses ("(lit. ...)") so the model outputs clean English.
  4. Fix template missing-preposition typos ("listen me" -> "listen to me", "reply someone" -> "reply to someone").
  5. Strict zero-leakage decontamination against ALL held-out benchmarks (including the 12 frozen tests).
  6. Balanced blend: 40% cleaned targeted 5100 (2x upsampled) + 60% natural multi-clause Darija replay.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sllm_translator.normalizer import normalize_darija, normalize_english

UPLOAD_CSV = Path("/home/antigravity/upload/9b52ab9b-f184-404d-ae5d-3667648a7ddc/darija_to_english_targeted_5100.csv")
PROC_DIR = ROOT / "data" / "processed"
BENCH_DIR = ROOT / "data" / "benchmarks"
REPORT_DIR = ROOT / "reports"

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_LIT_PAREN_RE = re.compile(r"\s*\(lit\.[^)]*\)", re.IGNORECASE)
_SLASH_ALT_RE = re.compile(r"\s*/\s*[^.!?]+")

# Clean template missing-preposition typos
_PREP_FIXES = [
    (re.compile(r"\blisten\s+(me|him|her|them|us|you|anyone|someone|people)\b", re.IGNORECASE), r"listen to \1"),
    (re.compile(r"\breply\s+(me|him|her|them|us|you|anyone|someone|people)\b", re.IGNORECASE), r"reply to \1"),
    (re.compile(r"\bwait\s+(me|him|her|them|us|you|anyone|someone)\b", re.IGNORECASE), r"wait for \1"),
]


def norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def clean_english_target(text: str) -> str:
    text = normalize_english(text)
    # Remove parenthetical literal glosses "(lit. ...)"
    text = _LIT_PAREN_RE.sub("", text)
    # Resolve "A / B." -> "A." while preserving terminal punctuation
    if " / " in text:
        end_punct = text[-1] if text[-1] in ".!?" else ""
        primary = text.split(" / ", 1)[0].strip()
        if end_punct and not primary.endswith(tuple(".!?")):
            primary += end_punct
        text = primary
    for pat, repl in _PREP_FIXES:
        text = pat.sub(repl, text)
    text = re.sub(r"\s+([.!?,;:])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_all_blocked_keys() -> Set[str]:
    blocked: Set[str] = set()
    for p in BENCH_DIR.glob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "ary" in row:
                blocked.add(norm_key(normalize_darija(row["ary"])))
            if "en" in row:
                blocked.add(norm_key(normalize_english(row["en"])))
    for pq_name in ["val_ar.parquet", "test_ar.parquet"]:
        p = PROC_DIR / pq_name
        if p.exists():
            t = pq.read_table(p, columns=["en", "ary"])
            for e, a in zip(t["en"].to_pylist(), t["ary"].to_pylist()):
                blocked.add(norm_key(e))
                blocked.add(norm_key(a))
    return blocked


def main() -> None:
    rng = random.Random(42)
    blocked = load_all_blocked_keys()
    print(f"Loaded {len(blocked):,} held-out blocked keys for zero-leakage decontamination.")

    df = pd.read_csv(UPLOAD_CSV)
    stats = Counter()
    cleaned_targeted: List[Dict] = []
    seen: Set[bytes] = set()

    for _, row in df.iterrows():
        ary = normalize_darija(str(row["darija_arabic"]))
        en_raw = str(row["english_us"])
        en = clean_english_target(en_raw)
        if en != normalize_english(en_raw):
            stats["english_polished"] += 1

        if len(ary) < 2 or len(en) < 2:
            stats["dropped_short"] += 1
            continue
        ar_no_sp = ary.replace(" ", "")
        if not ar_no_sp or len(_ARABIC_RE.findall(ar_no_sp)) / len(ar_no_sp) < 0.45:
            stats["dropped_non_arabic"] += 1
            continue
        if norm_key(ary) in blocked or norm_key(en) in blocked:
            stats["dropped_benchmark_leak"] += 1
            continue

        h = hashlib.blake2b(f"{norm_key(ary)}|||{norm_key(en)}".encode("utf-8"), digest_size=12).digest()
        if h in seen:
            stats["dropped_dup"] += 1
            continue
        seen.add(h)
        cleaned_targeted.append({
            "en": en,
            "ary": ary,
            "source": f"targeted5100:{row['category']}",
            "quality": 3,
        })
        stats[f"kept_{row['category']}"] += 1

    print(f"Cleaned targeted 5100 CSV: {len(df):,} -> {len(cleaned_targeted):,} clean unique pairs.")
    pq.write_table(pa.Table.from_pylist(cleaned_targeted), PROC_DIR / "targeted_5100_clean.parquet", compression="zstd")

    # Blend: 2x upsampled cleaned targeted 5100 (~9,600) + 14,400 natural multi-clause Darija replay (60%)
    nat_tbl = pq.read_table(PROC_DIR / "train_targeted_ary_en.parquet", columns=["en", "ary", "source", "quality"])
    nat_rows = [
        {"en": e, "ary": a, "source": s, "quality": q}
        for e, a, s, q in zip(
            nat_tbl["en"].to_pylist(),
            nat_tbl["ary"].to_pylist(),
            nat_tbl["source"].to_pylist(),
            nat_tbl["quality"].to_pylist(),
        )
    ]
    rng.shuffle(nat_rows)
    nat_replay = nat_rows[:14400]

    v4_rows = cleaned_targeted + cleaned_targeted + nat_replay
    rng.shuffle(v4_rows)
    out_v4 = PROC_DIR / "train_v4_targeted.parquet"
    pq.write_table(pa.Table.from_pylist(v4_rows), out_v4, compression="zstd")

    summary = {
        "upload_raw_rows": len(df),
        "cleaned_targeted_unique": len(cleaned_targeted),
        "v4_total_rows": len(v4_rows),
        "v4_targeted_2x_rows": len(cleaned_targeted) * 2,
        "v4_natural_replay_rows": len(nat_replay),
        "stats": dict(stats),
    }
    (REPORT_DIR / "targeted_5100_v4_stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== TARGETED 5100 & V4 CURRICULUM SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
