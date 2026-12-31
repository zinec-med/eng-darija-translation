#!/usr/bin/env python3
"""Build firewall-verified V16 master training dataset for 6E/6D + 20k ARY -> EN."""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from harness.contamination import ContaminationFirewall  # noqa: E402

AR_RE = re.compile(r"[\u0600-\u06FF]")
LAT_RE = re.compile(r"[a-zA-Z]")


def parse_jsonl_robust(path: Path) -> List[Dict[str, str]]:
    raw = path.read_text(encoding="utf-8")
    rows: List[Dict[str, str]] = []
    dec = json.JSONDecoder()
    i, n = 0, len(raw)
    while i < n:
        while i < n and raw[i] in " \t\r\n,[]":
            i += 1
        if i >= n:
            break
        if raw[i] == "{":
            try:
                obj, j = dec.raw_decode(raw, i)
                if isinstance(obj, dict) and "ary" in obj and "en" in obj:
                    rows.append({"ary": str(obj["ary"]).strip(), "en": str(obj["en"]).strip()})
                i = j
            except json.JSONDecodeError:
                i += 1
        else:
            i += 1
    return rows


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    rng = np.random.default_rng(2028)

    fw = ContaminationFirewall(max_jaccard=0.55, max_cosine=0.85, use_embeddings=True)
    print(f"Firewall active: {len(fw.blocked_ary_keys)} ary keys, {len(fw.blocked_en_keys)} en keys (incl. Hard Exam 1 & 2).")

    # 1. Quality gate /tmp/distill_v16/*.jsonl
    v16_raw: List[Dict[str, str]] = []
    seen = set()
    print("\n=== QUALITY GATE ON /tmp/distill_v16 ===")
    for p in sorted(Path("/tmp/distill_v16").glob("*.jsonl")):
        rows = parse_jsonl_robust(p)
        kept = []
        pref4 = Counter()
        for r in rows:
            a, e = r["ary"], r["en"]
            if len(a) < 15 or len(e) < 15 or len(AR_RE.findall(a)) < 10 or LAT_RE.search(a) or AR_RE.search(e) or len(LAT_RE.findall(e)) < 12:
                continue
            if a in seen:
                continue
            w = a.split()
            if len(w) >= 4:
                pref4[" ".join(w[:4])] += 1
            kept.append({"ary": a, "en": e, "source": f"v16:{p.stem}"})
        uniq = len({r["ary"] for r in kept}) / max(1, len(rows))
        top_p = (pref4.most_common(1)[0][1] / max(1, len(kept))) if pref4 else 0.0
        if len(kept) >= 40 and top_p <= 0.28:
            for r in kept:
                seen.add(r["ary"])
            v16_raw.extend(kept)
            print(f"  [PASS  ] {p.stem:18s}: kept {len(kept):2d}/{len(rows):2d} (uniq={uniq:.2f}, top_pref4={top_p:.2f})")
        else:
            print(f"  [REJECT] {p.stem:18s}: kept {len(kept):2d}/{len(rows):2d} (uniq={uniq:.2f}, top_pref4={top_p:.2f})")

    clean_v16, st16 = fw.filter_pairs(v16_raw)
    print(f"\nV16 after Contamination Firewall: {st16}")
    pd.DataFrame(clean_v16).to_parquet(ROOT / "data" / "processed" / "v16_verified.parquet", index=False)

    # 2. Gather ALL earlier verified Gemini pairs (v11+v12+v13+v14) and run updated Firewall (now incl. Exam 1 & 2!)
    prev_rows: List[Dict[str, str]] = []
    for pq_name in [
        "v14_phase2_verified.parquet",
        "v12_targeted_1000_verified.parquet",
        "gemini_distill_verified.parquet",
    ]:
        pq = ROOT / "data" / "processed" / pq_name
        if pq.exists():
            for row in pd.read_parquet(pq).to_dict("records"):
                a, e = str(row["ary"]).strip(), str(row["en"]).strip()
                if a and e and a not in seen:
                    seen.add(a)
                    prev_rows.append({"ary": a, "en": e, "source": str(row.get("source", pq_name))})
    pq13 = ROOT / "data" / "processed" / "train_v13_targeted.parquet"
    if pq13.exists():
        df13 = pd.read_parquet(pq13)
        for row in df13[df13["source"].astype(str).str.startswith("v13_targeted:")].drop_duplicates(subset=["ary"]).to_dict("records"):
            a, e = str(row["ary"]).strip(), str(row["en"]).strip()
            if a and e and a not in seen:
                seen.add(a)
                prev_rows.append({"ary": a, "en": e, "source": str(row["source"])})

    clean_prev, st_prev = fw.filter_pairs(prev_rows)
    print(f"Previous Gemini pairs (v11-v14) after Firewall: {st_prev}")

    # 3. Sample 7,500 clean real Darija replay rows (fast Jaccard-only first, then cosine on selected)
    df_real = pd.read_parquet(ROOT / "data" / "processed" / "train_exp_b_clean.parquet")
    df_real = df_real[df_real["ary"].astype(str).str.len().between(15, 280) & df_real["en"].astype(str).str.len().between(15, 320)]
    idx_s = rng.choice(len(df_real), size=min(7000, len(df_real)), replace=False)
    cand_real = [
        {"ary": str(r["ary"]).strip(), "en": str(r["en"]).strip(), "source": str(r.get("source", "clean_real"))}
        for r in df_real.iloc[idx_s].to_dict("records")
        if str(r["ary"]).strip() not in seen
    ]
    clean_real, st_real = fw.filter_pairs(cand_real)
    print(f"Clean real replay after Firewall: {st_real}")

    # 4. Assemble V16 master training set (~14,000 rows: q3=7,000 [v16 x3 + ALL v11-v14] + q2=7,000 clean real)
    q3 = [{**r, "quality": 3} for _ in range(3) for r in clean_v16]
    q3.extend({**r, "quality": 3} for r in clean_prev)
    q2 = [{**r, "quality": 2} for r in clean_real[: len(q3)]]
    df_all = pd.DataFrame(q3 + q2).sample(frac=1.0, random_state=2028).reset_index(drop=True)
    out_p = ROOT / "data" / "processed" / "train_v16_6e6d.parquet"
    df_all.to_parquet(out_p, index=False)
    print(f"\nSaved {out_p}: {len(df_all):,} rows (q3={len(q3):,}, q2={len(q2):,})")


if __name__ == "__main__":
    main()
