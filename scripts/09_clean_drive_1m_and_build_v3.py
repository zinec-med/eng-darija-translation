#!/usr/bin/env python3
"""Clean, normalize, deduplicate, and decontaminate the 1M Google Drive dataset
(darija_to_english_1m.csv), carve out a held-out 1,000-pair test split, and build
a balanced v3 master curriculum combining:
  - 25% maximally diverse, template-stratified pairs from the 1M Drive dataset
    (covers every Moroccan verb conjugation, ما...ش negation, pronoun, number, and noun)
  - 75% natural complex Moroccan Darija pairs from our 622k curated corpus
    (preserves multi-clause syntax, conditionals, relative clauses, idioms, and natural fluency)
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sllm_translator.normalizer import normalize_darija, normalize_english

DRIVE_CSV = ROOT / "data" / "drive_1m" / "darija_to_english_1m.csv"
PROC_DIR = ROOT / "data" / "processed"
BENCH_DIR = ROOT / "data" / "benchmarks"
REPORT_DIR = ROOT / "reports"

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_RE = re.compile(r"[a-zA-Z]")


def norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def load_all_blocked_keys() -> Set[str]:
    """Collect every sentence from all held-out benchmarks & val/test splits for zero-leakage."""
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

    print(f"Reading {DRIVE_CSV}...")
    df = pd.read_csv(DRIVE_CSV, usecols=["darija_arabic", "english_us", "category"])
    raw_count = len(df)

    clean_rows: List[Dict] = []
    seen_hashes: Set[bytes] = set()
    stats = Counter()

    for ary_raw, en_raw, cat in zip(df["darija_arabic"], df["english_us"], df["category"]):
        if not isinstance(ary_raw, str) or not isinstance(en_raw, str):
            stats["dropped_null"] += 1
            continue
        ary = normalize_darija(ary_raw)
        en = normalize_english(en_raw)
        if len(ary) < 2 or len(en) < 2 or len(ary) > 400 or len(en) > 400:
            stats["dropped_len"] += 1
            continue
        ar_no_sp = ary.replace(" ", "")
        en_no_sp = en.replace(" ", "")
        if not ar_no_sp or not en_no_sp:
            stats["dropped_empty"] += 1
            continue
        if len(_ARABIC_RE.findall(ar_no_sp)) / len(ar_no_sp) < 0.50:
            stats["dropped_non_arabic"] += 1
            continue
        if len(_LATIN_RE.findall(en_no_sp)) / len(en_no_sp) < 0.50:
            stats["dropped_non_english"] += 1
            continue
        if norm_key(ary) in blocked or norm_key(en) in blocked:
            stats["dropped_benchmark_leak"] += 1
            continue

        h = hashlib.blake2b(f"{norm_key(ary)}|||{norm_key(en)}".encode("utf-8"), digest_size=12).digest()
        if h in seen_hashes:
            stats["dropped_dup"] += 1
            continue
        seen_hashes.add(h)
        clean_rows.append({"en": en, "ary": ary, "source": f"drive1m:{cat}", "quality": 3})
        stats[f"kept_{cat}"] += 1

    del df
    print(f"Cleaned Drive-1M: {raw_count:,} -> {len(clean_rows):,} unique clean Arabic-script pairs.")

    # Save full cleaned Drive-1M parquet for future GPU scaling
    rng.shuffle(clean_rows)
    drive_test = clean_rows[:1000]
    drive_train_pool = clean_rows[1000:]

    # Save 1,000-pair held-out Drive-1M test set
    drive_test_path = BENCH_DIR / "drive_1m_test.jsonl"
    with drive_test_path.open("w", encoding="utf-8") as f:
        for i, item in enumerate(drive_test, 1):
            f.write(json.dumps({"id": i, "ary": item["ary"], "en": item["en"], "source": item["source"]}, ensure_ascii=False) + "\n")
    print(f"Saved 1,000 held-out Drive-1M test pairs -> {drive_test_path}")

    pq.write_table(pa.Table.from_pylist(drive_train_pool), PROC_DIR / "drive_1m_clean.parquet", compression="zstd")
    print(f"Saved {len(drive_train_pool):,} cleaned Drive-1M train pairs -> {PROC_DIR / 'drive_1m_clean.parquet'}")

    # Template-diversity subsampling: group by (category, first 2 Darija words) so every verb,
    # negation, pronoun, and subject pattern is represented uniformly without over-repeating templates!
    buckets: Dict[str, List[Dict]] = defaultdict(list)
    for row in drive_train_pool:
        words = row["ary"].split()
        prefix = " ".join(words[:2]) if len(words) >= 2 else (words[0] if words else "")
        key = f"{row['source']}|{prefix}"
        buckets[key].append(row)

    print(f"Found {len(buckets):,} distinct (category + verb/subject prefix) skeletons in Drive-1M.")
    for k in buckets:
        rng.shuffle(buckets[k])

    # Round-robin across all skeletons until we collect 10,000 maximally diverse Drive-1M pairs
    target_drive = 10000
    diverse_drive: List[Dict] = []
    bucket_keys = list(buckets.keys())
    rng.shuffle(bucket_keys)
    round_idx = 0
    while len(diverse_drive) < target_drive:
        added_this_round = 0
        for k in bucket_keys:
            if round_idx < len(buckets[k]):
                diverse_drive.append(buckets[k][round_idx])
                added_this_round += 1
                if len(diverse_drive) >= target_drive:
                    break
        if added_this_round == 0:
            break
        round_idx += 1

    # Load our 40,500 natural targeted 8-category curriculum and take 30,500 pairs (75% natural + 25% Drive-1M)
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
    nat_selected = nat_rows[:30500]

    v3_master = diverse_drive + nat_selected
    rng.shuffle(v3_master)

    out_master = PROC_DIR / "train_v3_master.parquet"
    pq.write_table(pa.Table.from_pylist(v3_master), out_master, compression="zstd")

    summary = {
        "drive_1m_raw": raw_count,
        "drive_1m_clean_unique": len(clean_rows),
        "drive_1m_heldout_test": len(drive_test),
        "drive_1m_skeleton_buckets": len(buckets),
        "v3_master_total": len(v3_master),
        "v3_drive_1m_diverse_25pct": len(diverse_drive),
        "v3_natural_targeted_75pct": len(nat_selected),
        "filter_stats": dict(stats),
    }
    (REPORT_DIR / "drive_1m_and_v3_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== DRIVE-1M & V3 MASTER CURRICULUM SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
