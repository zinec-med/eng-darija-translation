#!/usr/bin/env python3
"""Harvest additional ungated clean Moroccan Darija <-> English datasets from Hugging Face
(arabml_darija_english_parallel_dataset, darija_translation_transliteration, 7ive/darija-english),
strictly clean & decontaminate them, and merge into data/processed/train_v5_sota_clean.parquet.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sllm_translator.normalizer import normalize_darija, normalize_english

_AR = re.compile(r"[\u0600-\u06FF]")
_LAT = re.compile(r"[a-zA-Z]")
_ALPACA = re.compile(r"(?:###\s*(?:التعليمات|الجواب|Instruction|Response)|^\s*Output:|^\s*الجواب:)", re.I)


def nk(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


def main() -> None:
    blocked = set()
    for p in (ROOT / "data" / "benchmarks").glob("*.jsonl"):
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

    v5_p = ROOT / "data" / "processed" / "train_v5_sota_clean.parquet"
    rows = pq.read_table(v5_p).to_pylist()
    seen = {hashlib.blake2b(f"{nk(r['ary'])}|||{nk(r['en'])}".encode(), digest_size=12).digest() for r in rows}

    candidates = [
        "AbderrahmanSkiredj1/arabml_darija_english_parallel_dataset",
        "Haitam03/darija_translation_transliteration",
        "7ive/darija-english",
    ]
    added_total = 0
    for ds_id in candidates:
        try:
            ds = load_dataset(ds_id, split="train", cache_dir=str(ROOT / "data" / "hf_cache"))
            cols = ds.column_names
            print(f"Loaded {ds_id}: {len(ds):,} rows, cols={cols}")
            en_c = next((c for c in cols if any(k in c.lower() for k in ["eng", "en"])), None)
            ar_c = next((c for c in cols if any(k in c.lower() for k in ["darija_ar", "arabic", "ary", "darija"])), None)
            if not en_c or not ar_c:
                print(f"  Skip {ds_id}: could not map cols {cols}")
                continue
            added = 0
            for r in ds:
                e = normalize_english(str(r.get(en_c) or ""))
                a = normalize_darija(str(r.get(ar_c) or ""))
                if len(a) < 3 or len(e) < 3 or len(a) > 350 or len(e) > 350:
                    continue
                if _ALPACA.search(a) or _ALPACA.search(e):
                    continue
                a_ns, e_ns = a.replace(" ", ""), e.replace(" ", "")
                if not a_ns or not e_ns:
                    continue
                if len(_AR.findall(a_ns)) / len(a_ns) < 0.45 or len(_LAT.findall(e_ns)) / len(e_ns) < 0.45:
                    continue
                if nk(a) in blocked or nk(e) in blocked:
                    continue
                h = hashlib.blake2b(f"{nk(a)}|||{nk(e)}".encode(), digest_size=12).digest()
                if h in seen:
                    continue
                seen.add(h)
                rows.append({"en": e, "ary": a, "source": f"web:{ds_id.split('/')[-1]}", "quality": 3})
                added += 1
            added_total += added
            print(f"  Added {added:,} new clean Arabic-script pairs from {ds_id}")
        except Exception as ex:
            print(f"  WARN {ds_id}: {ex}")

    random.Random(42).shuffle(rows)
    pq.write_table(pa.Table.from_pylist(rows), v5_p, compression="zstd")
    print(f"Total v5 ultra-clean pairs ready: {len(rows):,} (+{added_total:,} newly harvested from web)")


if __name__ == "__main__":
    main()
