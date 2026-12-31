#!/usr/bin/env python3
"""Strict automated quality gate + Controlled A/B Dataset Builder for V13 Experiment.

Verifies all 20 batches in /tmp/distill_v13/*.jsonl (4 categories x 250 = 1,000 pairs)
against ALL 165 frozen evaluation sentences (100 Gold + 10 V1 + 15 V2 + 20 B3 + 20 B4
+ all earlier suites) via exact + 55% Jaccard zero-leakage checks.

Creates TWO STRICTLY EQUAL-SIZED training sets (6,000 rows each) for our controlled A/B test:
  1. data/processed/train_v13_targeted.parquet:
       Verified 4-category targeted Gemini pairs (~1,000 x 3 = 3,000) + 3,000 clean real Darija replay
  2. data/processed/train_v13_random_control.parquet:
       EXACT same row count (6,000) sampled uniformly at random from existing clean corpus
       (train_exp_b_clean.parquet) with zero overlap with any benchmark!
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sllm_translator.normalizer import normalize_darija, normalize_english

PROC_DIR = ROOT / "data" / "processed"
BENCH_DIR = ROOT / "data" / "benchmarks"
V13_DIR = Path("/tmp/distill_v13")


def nk(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


def load_blocked() -> Tuple[Set[str], List[Set[str]]]:
    blocked: Set[str] = set()
    wordsets: List[Set[str]] = []
    for p in BENCH_DIR.glob("*.jsonl"):
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if "ary" in r and r["ary"]:
                na = nk(normalize_darija(r["ary"]))
                blocked.add(na)
                ws = set(na.split())
                if len(ws) >= 6:
                    wordsets.append(ws)
            if "en" in r and r["en"]:
                blocked.add(nk(normalize_english(r["en"])))
    return blocked, wordsets


def too_close(ary_norm: str, wordsets: List[Set[str]], thresh: float = 0.55) -> bool:
    ws = set(ary_norm.split())
    if len(ws) < 6:
        return False
    for bws in wordsets:
        inter = len(ws & bws)
        if inter == 0:
            continue
        if inter / max(len(ws | bws), 1) >= thresh:
            return True
    return False


def main() -> None:
    rng = random.Random(202613)
    blocked, wordsets = load_blocked()
    print(f"Loaded {len(blocked):,} strictly blocked benchmark keys ({len(wordsets):,} Jaccard guards).")

    v13_rows: List[Dict] = []
    seen: Set[str] = set()
    cat_counts = Counter()

    print("\n=== QUALITY GATE ON 4-CATEGORY V13 GEMINI TEACHER FILES ===")
    for jf in sorted(V13_DIR.glob("*.jsonl")):
        tag = jf.stem
        cat = "_".join(tag.split("_")[:2])
        raw_rows = []
        for line in jf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            ary = normalize_darija(str(r.get("ary") or r.get("source") or ""))
            en = normalize_english(str(r.get("en") or r.get("hyp") or ""))
            if not ary or not en:
                continue
            if re.search(r"[\u0600-\u06FF]", en):
                continue
            if len(re.findall(r"[\u0600-\u06FF]", ary)) < 8 or len(re.findall(r"[a-zA-Z]", en)) < 8:
                continue
            wc_a, wc_e = len(ary.split()), len(en.split())
            if wc_a < 6 or wc_e < 6 or (wc_e / max(wc_a, 1)) < 0.45 or (wc_e / max(wc_a, 1)) > 2.5:
                continue
            raw_rows.append((ary, en))

        if not raw_rows:
            print(f"  [REJECT] {tag:22s}: 0 valid rows")
            continue

        pref4 = Counter(" ".join(a.split()[:4]) for a, _ in raw_rows)
        top_pref = pref4.most_common(1)[0][1] / len(raw_rows)
        uniq = len(set(nk(a) for a, _ in raw_rows)) / len(raw_rows)
        if top_pref > 0.25 or uniq < 0.80:
            print(f"  [REJECT] {tag:22s}: template-like (uniq={uniq:.2f}, top_pref4={top_pref:.2f})")
            continue

        kept = 0
        for a, e in raw_rows:
            ka, ke = nk(a), nk(e)
            if ka in blocked or ke in blocked or ka in seen:
                continue
            if too_close(ka, wordsets, thresh=0.55):
                continue
            seen.add(ka)
            v13_rows.append({"en": e, "ary": a, "source": f"v13_targeted:{tag}", "quality": 3})
            cat_counts[cat] += 1
            kept += 1
        print(f"  [PASS  ] {tag:22s}: kept {kept:2d}/{len(raw_rows):2d} (uniq={uniq:.2f}, top_pref4={top_pref:.2f})")

    print(f"\nTOTAL VERIFIED V13 TARGETED PAIRS: {len(v13_rows):,}")
    print("Per-category counts:", dict(sorted(cat_counts.items())))

    p_pure = PROC_DIR / "v13_targeted_1000_verified.parquet"
    pq.write_table(pa.Table.from_pylist(v13_rows), p_pure, compression="zstd")

    # Load clean pool from train_exp_b_clean.parquet (strictly excluding blocked benchmarks)
    t_b = pq.read_table(PROC_DIR / "train_exp_b_clean.parquet").to_pylist()
    clean_pool = [r for r in t_b if nk(r["ary"]) not in blocked and nk(r["en"]) not in blocked and nk(r["ary"]) not in seen]
    rng.shuffle(clean_pool)

    # Exact equal-sized controlled A/B datasets (N = len(v13_rows)*3 + 3000 ~= 6,000 rows each!)
    targeted_mix = v13_rows * 3 + [dict(r, quality=2) for r in clean_pool[:3000]]
    rng.shuffle(targeted_mix)
    n_total = len(targeted_mix)

    # Random control: EXACT same N rows sampled randomly from clean_pool (no targeted Gemini pairs!)
    random_control = [dict(r, quality=3 if i < n_total // 2 else 2) for i, r in enumerate(clean_pool[:n_total])]
    rng.shuffle(random_control)

    p_tgt = PROC_DIR / "train_v13_targeted.parquet"
    p_rnd = PROC_DIR / "train_v13_random_control.parquet"
    pq.write_table(pa.Table.from_pylist(targeted_mix), p_tgt, compression="zstd")
    pq.write_table(pa.Table.from_pylist(random_control), p_rnd, compression="zstd")

    print(f"\nSaved EQUAL-SIZED A/B datasets ({n_total:,} rows each):")
    print(f"  Targeted -> {p_tgt}")
    print(f"  Random   -> {p_rnd}")


if __name__ == "__main__":
    main()
