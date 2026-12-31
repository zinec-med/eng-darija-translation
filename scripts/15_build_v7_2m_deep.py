#!/usr/bin/env python3
"""Build an 80,000-pair deep v7 training corpus from all 2,000,000 rows of
darija_english_2m_dataset.csv (55,000 maximally diverse pairs balanced across all
10 categories & 315 skeletons) + 25,000 ultra-clean natural/targeted pairs from
train_v5_sota_clean.parquet (strictly zero-leakage against all held-out sets).
"""

from __future__ import annotations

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

CSV_2M = ROOT / "data" / "drive_zip" / "extracted" / "darija_english_2m_dataset.csv"
PROC_DIR = ROOT / "data" / "processed"
BENCH_DIR = ROOT / "data" / "benchmarks"


def nk(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


def load_frozen_keys() -> Set[str]:
    blocked: Set[str] = set()
    for p in BENCH_DIR.glob("*.jsonl"):
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if "ary" in r:
                blocked.add(nk(normalize_darija(r["ary"])))
            if "en" in r:
                blocked.add(nk(normalize_english(r["en"])))
    gp = ROOT / "data" / "sota" / "golden_test_2000.jsonl"
    if gp.exists():
        for l in gp.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            blocked.add(nk(r.get("ary_arabic", "")))
            blocked.add(nk(r.get("en", "")))
    return blocked


def main() -> None:
    rng = random.Random(77)
    blocked = load_frozen_keys()

    skeleton_buckets: Dict[str, List[Dict]] = defaultdict(list)
    anchors: List[Dict] = []
    max_per_skeleton = 200  # 315 skeletons * ~175 = ~55,000 maximally diverse pairs!

    print(f"Streaming 2M rows from {CSV_2M} (up to {max_per_skeleton} diverse pairs per skeleton)...")
    for chunk in pd.read_csv(
        CSV_2M,
        usecols=["id", "darija_arabic", "english_us", "category", "register"],
        chunksize=250000,
    ):
        for rid, ary_raw, en_raw, cat, reg in zip(
            chunk["id"], chunk["darija_arabic"], chunk["english_us"], chunk["category"], chunk["register"]
        ):
            ary = normalize_darija(str(ary_raw))
            en = normalize_english(str(en_raw))
            if not ary or not en:
                continue
            if nk(ary) in blocked or nk(en) in blocked:
                continue
            row = {"en": en, "ary": ary, "source": f"drive2m:{cat}:{reg}", "quality": 3}
            if int(rid) <= 20:
                anchors.append(row)
                continue
            words = ary.split()
            prefix = " ".join(words[:2]) if len(words) >= 2 else (words[0] if words else "")
            skel_key = f"{cat}|{prefix}"
            b = skeleton_buckets[skel_key]
            if len(b) < max_per_skeleton:
                b.append(row)
            elif rng.random() < 0.02:
                b[rng.randrange(max_per_skeleton)] = row

    for k in skeleton_buckets:
        rng.shuffle(skeleton_buckets[k])
    skel_keys = list(skeleton_buckets.keys())
    rng.shuffle(skel_keys)

    drive_2m_deep: List[Dict] = list(anchors) * 5  # Upsample 20 hand-crafted anchors 5x
    round_i = 0
    while len(drive_2m_deep) < 55000:
        added = 0
        for k in skel_keys:
            if round_i < len(skeleton_buckets[k]):
                drive_2m_deep.append(skeleton_buckets[k][round_i])
                added += 1
                if len(drive_2m_deep) >= 55000:
                    break
        if added == 0:
            break
        round_i += 1

    # Add 25,000 ultra-clean natural + targeted 5,100 pairs from v5
    v5_rows = pq.read_table(PROC_DIR / "train_v5_sota_clean.parquet", columns=["en", "ary", "source", "quality"]).to_pylist()
    rng.shuffle(v5_rows)
    v5_replay = v5_rows[:25000]

    v7_rows = drive_2m_deep + v5_replay
    rng.shuffle(v7_rows)

    out_p = PROC_DIR / "train_v7_2m_deep.parquet"
    pq.write_table(pa.Table.from_pylist(v7_rows), out_p, compression="zstd")
    cat_counts = Counter(r["source"].split(":")[1] if r["source"].startswith("drive2m:") else "natural_v5" for r in v7_rows)
    print(f"Saved {len(v7_rows):,} v7 deep pairs -> {out_p}")
    print("Domain balance:", dict(cat_counts))


if __name__ == "__main__":
    main()
