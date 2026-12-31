#!/usr/bin/env python3
"""Strict automated quality gate for the 1,000-pair 5-category Gemini teacher dataset
(/tmp/distill_v12/*.jsonl), merged with our 1,262 verified Gemini pairs and pure real Darija.

Zero-leakage guards cover EVERY frozen evaluation set:
  - darija_100_gold_benchmark.jsonl (100)
  - adversarial_10_stress.jsonl     (10)
  - adversarial_15_v2.jsonl         (15)
  - adversarial_20_b3_sources.jsonl (20)
  - all earlier suites              (diag_12, custom_hard_30, long_stress_20, etc.)

Outputs:
  - data/processed/v12_targeted_1000_verified.parquet
  - data/processed/train_v12_distilled.parquet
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
V12_DIR = Path("/tmp/distill_v12")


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
    rng = random.Random(20261231)
    blocked, wordsets = load_blocked()
    print(f"Loaded {len(blocked):,} strictly blocked benchmark keys ({len(wordsets):,} Jaccard guards).")

    v12_rows: List[Dict] = []
    seen: Set[str] = set()
    cat_counts = Counter()

    print("\n=== QUALITY GATE ON 5-CATEGORY V12 GEMINI TEACHER FILES ===")
    for jf in sorted(V12_DIR.glob("*.jsonl")):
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
            v12_rows.append({"en": e, "ary": a, "source": f"v12_gemini:{tag}", "quality": 3})
            cat_counts[cat] += 1
            kept += 1
        print(f"  [PASS  ] {tag:22s}: kept {kept:2d}/{len(raw_rows):2d} (uniq={uniq:.2f}, top_pref4={top_pref:.2f})")

    print(f"\nTOTAL VERIFIED V12 5-CATEGORY PAIRS: {len(v12_rows):,}")
    print("Per-category counts:", dict(sorted(cat_counts.items())))

    p_v12 = PROC_DIR / "v12_targeted_1000_verified.parquet"
    pq.write_table(pa.Table.from_pylist(v12_rows), p_v12, compression="zstd")

    # Merge with our 1,262 verified Gemini pairs from earlier waves (filtering against new Batch 3 blocklist too!)
    prev_gem = pq.read_table(PROC_DIR / "gemini_distill_verified.parquet").to_pylist()
    prev_clean = []
    for r in prev_gem:
        ka, ke = nk(r["ary"]), nk(r["en"])
        if ka in blocked or ke in blocked or ka in seen:
            continue
        if too_close(ka, wordsets, thresh=0.55):
            continue
        seen.add(ka)
        prev_clean.append(r)

    # Also pull clean dialect-pure real Darija + skeleton-deduped replay from Experiment B
    t_b = pq.read_table(PROC_DIR / "train_exp_b_clean.parquet").to_pylist()
    clean_real = [r for r in t_b if str(r["source"]).startswith("clean_real:") and nk(r["ary"]) not in seen and nk(r["ary"]) not in blocked]
    dedup_synth = [r for r in t_b if not str(r["source"]).startswith("clean_real:") and nk(r["ary"]) not in seen and nk(r["ary"]) not in blocked]
    rng.shuffle(clean_real)
    rng.shuffle(dedup_synth)

    # v12 Master Distilled Mix (~18,000 rows):
    #   - New 5-category targeted Gemini pairs x4 (~3,800 rows, q3)
    #   - Earlier verified Gemini pairs x2 (~2,500 rows, q3)
    #   - Pure dialect-clean real Darija (9,500 rows, q3, ZERO opus_books!)
    #   - Skeleton-deduped structured replay (2,200 rows, q2)
    mix = v12_rows * 4 + prev_clean * 2 + clean_real[:9500] + dedup_synth[:2200]
    rng.shuffle(mix)

    p_mix = PROC_DIR / "train_v12_distilled.parquet"
    pq.write_table(pa.Table.from_pylist(mix), p_mix, compression="zstd")
    print(f"\nSaved v12 master distilled dataset ({len(mix):,} rows) -> {p_mix}")
    print("Source mix:", dict(Counter(str(r["source"]).split(":")[0] for r in mix)))


if __name__ == "__main__":
    main()
