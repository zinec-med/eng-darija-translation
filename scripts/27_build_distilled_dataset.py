#!/usr/bin/env python3
"""Consolidate all Gemini flash_lite teacher-distilled batches (/tmp/distill_out/*.jsonl),
enforce strict zero-leakage (exact + 55% Jaccard guard against ALL 125 frozen eval sentences
+ earlier suites), and build:
  1. data/processed/gemini_distill_clean.parquet  (pure teacher-distilled pairs)
  2. data/processed/train_exp_d_distilled.parquet (Gemini-distilled + Experiment B clean corpus)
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
DISTILL_DIR = Path("/tmp/distill_out")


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
            if "ary" in r:
                na = nk(normalize_darija(r["ary"]))
                blocked.add(na)
                ws = set(na.split())
                if len(ws) >= 6:
                    wordsets.append(ws)
            if "en" in r:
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
    rng = random.Random(202612)
    blocked, wordsets = load_blocked()

    distilled: List[Dict] = []
    seen: Set[str] = set()
    dropped = Counter()
    by_file = Counter()

    for jf in sorted(DISTILL_DIR.glob("*.jsonl")):
        tag = jf.stem
        for line in jf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                dropped["json_err"] += 1
                continue
            ary_raw = r.get("ary") or r.get("source") or ""
            en_raw = r.get("en") or r.get("hyp") or r.get("translation") or ""
            ary = normalize_darija(str(ary_raw))
            en = normalize_english(str(en_raw))
            if not ary or not en:
                dropped["empty"] += 1
                continue
            # Ensure Arabic script in Darija and Latin script in English
            if len(re.findall(r"[\u0600-\u06FF]", ary)) < 5 or len(re.findall(r"[a-zA-Z]", en)) < 5:
                dropped["script"] += 1
                continue
            ka, ke = nk(ary), nk(en)
            if ka in blocked or ke in blocked:
                dropped["exact_bench"] += 1
                continue
            if ka in seen:
                dropped["dup"] += 1
                continue
            if too_close(ka, wordsets, thresh=0.55):
                dropped["jaccard_bench"] += 1
                continue
            seen.add(ka)
            distilled.append({"en": en, "ary": ary, "source": f"gemini_teacher:{tag}", "quality": 3})
            by_file[tag] += 1

    print(f"Loaded {len(distilled):,} verified zero-leakage Gemini teacher pairs (dropped={dict(dropped)}).")
    for k, v in sorted(by_file.items()):
        print(f"  {k:34s}: {v:4d}")

    p_pure = PROC_DIR / "gemini_distill_clean.parquet"
    pq.write_table(pa.Table.from_pylist(distilled), p_pure, compression="zstd")
    print(f"Saved pure distilled dataset -> {p_pure}")

    # Blend Experiment D training corpus:
    #   - Gemini teacher pairs upsampled 4x (~7,000 rows, q3) -> strong supervision on idioms, sarcasm, counterfactuals, multi-actor, long context
    #   - Clean dialect-pure real Darija from Experiment B (10,000 rows, q3) -> broad lexical & everyday coverage, ZERO opus_books!
    #   - Skeleton-deduped synthetic replay (2,500 rows, q2) -> preserves >=95% on structured suites without overfitting!
    t_b = pq.read_table(PROC_DIR / "train_exp_b_clean.parquet").to_pylist()
    clean_real = [r for r in t_b if str(r["source"]).startswith("clean_real:") and nk(r["ary"]) not in seen]
    dedup_synth = [r for r in t_b if not str(r["source"]).startswith("clean_real:") and nk(r["ary"]) not in seen]
    rng.shuffle(clean_real)
    rng.shuffle(dedup_synth)

    exp_d_rows = distilled * 4 + clean_real[:10000] + dedup_synth[:2500]
    rng.shuffle(exp_d_rows)

    p_d = PROC_DIR / "train_exp_d_distilled.parquet"
    pq.write_table(pa.Table.from_pylist(exp_d_rows), p_d, compression="zstd")
    print(f"\nSaved Experiment D distilled dataset ({len(exp_d_rows):,} rows) -> {p_d}")
    print("Source mix:", dict(Counter(str(r["source"]).split(":")[0] for r in exp_d_rows)))


if __name__ == "__main__":
    main()
