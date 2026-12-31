"""Build firewall-verified Phase 2 bidirectional SFT datasets (ary->en and en->ary).

Applies:
  1. Strict quality gate per generated file (valid JSONL, Arabic-only ary, English-only en,
     length & diversity check, zero template loops).
  2. Automated Contamination Firewall (harness/contamination.py): blocks exact match,
     >= 0.55 Jaccard, AND >= 0.85 BGE cosine similarity against all dev/probe/holdout/stress sets.
  3. Builds:
     - data/processed/train_v14_ary_to_en.parquet (Phase 2 targeted 800 x4 + V13/V12 replay + clean real replay)
     - data/processed/train_v14_en_to_ary.parquet (ALL verified natural Gemini pairs v11+v12+v13+v14 with zero MSA drift + clean real replay)
"""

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
from harness.evaluator import MSA_DRIFT_RE  # noqa: E402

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


def quality_gate_dir(src_dir: Path) -> List[Dict[str, str]]:
    verified: List[Dict[str, str]] = []
    seen_ary = set()
    print(f"\n=== QUALITY GATE ON {src_dir} ===")
    for p in sorted(src_dir.glob("*.jsonl")):
        rows = parse_jsonl_robust(p)
        kept: List[Dict[str, str]] = []
        pref4 = Counter()
        for r in rows:
            ary, en = r["ary"], r["en"]
            if len(ary) < 15 or len(en) < 15:
                continue
            if len(AR_RE.findall(ary)) < 10 or LAT_RE.search(ary):
                continue
            if AR_RE.search(en) or len(LAT_RE.findall(en)) < 12:
                continue
            if ary in seen_ary:
                continue
            w = ary.split()
            if len(w) >= 4:
                pref4[" ".join(w[:4])] += 1
            kept.append({"ary": ary, "en": en, "source": f"v14_p2:{p.stem}"})
        uniq = len({r["ary"] for r in kept}) / max(1, len(rows))
        top_p = (pref4.most_common(1)[0][1] / max(1, len(kept))) if pref4 else 0.0
        if len(kept) >= 40 and top_p <= 0.28:
            for r in kept:
                seen_ary.add(r["ary"])
            verified.extend(kept)
            print(f"  [PASS  ] {p.stem:22s}: kept {len(kept):2d}/{len(rows):2d} (uniq={uniq:.2f}, top_pref4={top_p:.2f})")
        else:
            print(f"  [REJECT] {p.stem:22s}: kept {len(kept):2d}/{len(rows):2d} (uniq={uniq:.2f}, top_pref4={top_p:.2f})")
    return verified


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    rng = np.random.default_rng(2026)

    fw = ContaminationFirewall(max_jaccard=0.55, max_cosine=0.85, use_embeddings=True)
    print(f"Contamination Firewall loaded: {len(fw.blocked_ary_keys)} ary keys, {len(fw.blocked_en_keys)} en keys.")

    # 1. Quality-gate + firewall-filter new Phase 2 800 pairs
    raw_v14 = quality_gate_dir(Path("/tmp/distill_v14"))
    clean_v14, st14 = fw.filter_pairs(raw_v14)
    print(f"V14 Phase 2 after Contamination Firewall: {st14}")

    # Save verified V14 Phase 2 pairs
    out_v14 = ROOT / "data" / "processed" / "v14_phase2_verified.parquet"
    pd.DataFrame(clean_v14).to_parquet(out_v14, index=False)

    # 2. Load previous verified Gemini sets (v11, v12, v13) and pass through updated Firewall too!
    prev_gemini: List[Dict[str, str]] = []
    for pq_name in [
        "gemini_distill_verified.parquet",
        "v12_targeted_1000_verified.parquet",
    ]:
        pq = ROOT / "data" / "processed" / pq_name
        if pq.exists():
            df = pd.read_parquet(pq)
            for row in df.to_dict("records"):
                prev_gemini.append({"ary": str(row["ary"]).strip(), "en": str(row["en"]).strip(), "source": str(row.get("source", pq_name))})
    # Also include verified v13 pairs from train_v13_targeted.parquet
    pq13 = ROOT / "data" / "processed" / "train_v13_targeted.parquet"
    if pq13.exists():
        df13 = pd.read_parquet(pq13)
        df13_t = df13[df13["source"].astype(str).str.startswith("v13_targeted:")].drop_duplicates(subset=["ary"])
        for row in df13_t.to_dict("records"):
            prev_gemini.append({"ary": str(row["ary"]).strip(), "en": str(row["en"]).strip(), "source": str(row["source"])})

    # Deduplicate prev_gemini and run Firewall
    seen = {r["ary"] for r in clean_v14}
    dedup_prev = []
    for r in prev_gemini:
        if r["ary"] not in seen:
            seen.add(r["ary"])
            dedup_prev.append(r)
    clean_prev, st_prev = fw.filter_pairs(dedup_prev)
    print(f"Previous Gemini pairs (v11+v12+v13) after updated Firewall: {st_prev}")

    # 3. Sample clean real replay from train_exp_b_clean.parquet and pass through Firewall
    df_real = pd.read_parquet(ROOT / "data" / "processed" / "train_exp_b_clean.parquet")
    df_real = df_real[df_real["ary"].astype(str).str.len().between(15, 280) & df_real["en"].astype(str).str.len().between(15, 320)]
    idx_sample = rng.choice(len(df_real), size=min(8000, len(df_real)), replace=False)
    cand_real = [
        {"ary": str(r["ary"]).strip(), "en": str(r["en"]).strip(), "source": str(r.get("source", "clean_real"))}
        for r in df_real.iloc[idx_sample].to_dict("records")
        if str(r["ary"]).strip() not in seen
    ]
    clean_real, st_real = fw.filter_pairs(cand_real)
    print(f"Clean real replay after Firewall: {st_real}")

    # 4. Build ary->en Phase 2 dataset (~9,000 rows: 4,500 q3 [v14 x4 + prev_gemini sample] + 4,500 q2 clean replay)
    q3_ae: List[Dict[str, object]] = []
    for _ in range(4):
        for r in clean_v14:
            q3_ae.append({**r, "quality": 3})
    # Add diverse v11/v12/v13 Gemini replay (up to 1,500) so we retain ALL earlier targeted gains
    prev_idx = rng.choice(len(clean_prev), size=min(1500, len(clean_prev)), replace=False)
    for i in prev_idx:
        q3_ae.append({**clean_prev[i], "quality": 3})
    q2_ae = [{**r, "quality": 2} for r in clean_real[: len(q3_ae)]]
    df_ae = pd.DataFrame(q3_ae + q2_ae).sample(frac=1.0, random_state=2026).reset_index(drop=True)
    out_ae = ROOT / "data" / "processed" / "train_v14_ary_to_en.parquet"
    df_ae.to_parquet(out_ae, index=False)
    print(f"\nSaved {out_ae} ({len(df_ae):,} rows: q3={len(q3_ae):,}, q2={len(q2_ae):,})")

    # 5. Build en->ary Phase 2 dataset (anti-MSA filtered! Drop any row whose Darija has MSA drift!)
    all_gemini_clean_ea = [r for r in (clean_v14 + clean_prev) if not MSA_DRIFT_RE.search(r["ary"])]
    real_clean_ea = [r for r in clean_real if not MSA_DRIFT_RE.search(r["ary"])]
    print(f"Anti-MSA filter for en->ary: kept {len(all_gemini_clean_ea)}/{len(clean_v14)+len(clean_prev)} Gemini, {len(real_clean_ea)}/{len(clean_real)} real")

    q3_ea = [{**r, "quality": 3} for r in all_gemini_clean_ea]
    # Upsample newest authentic v14 pairs x2 for en->ary
    v14_ea = [r for r in clean_v14 if not MSA_DRIFT_RE.search(r["ary"])]
    q3_ea.extend({**r, "quality": 3} for r in v14_ea)
    q2_ea = [{**r, "quality": 2} for r in real_clean_ea[: len(q3_ea)]]
    df_ea = pd.DataFrame(q3_ea + q2_ea).sample(frac=1.0, random_state=2026).reset_index(drop=True)
    out_ea = ROOT / "data" / "processed" / "train_v14_en_to_ary.parquet"
    df_ea.to_parquet(out_ea, index=False)
    print(f"Saved {out_ea} ({len(df_ea):,} rows: q3={len(q3_ea):,}, q2={len(q2_ea):,})")


if __name__ == "__main__":
    main()
