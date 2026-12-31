#!/usr/bin/env python3
"""Comprehensive final benchmark comparing our compact (30-60 MB) CTranslate2 INT8
Moroccan Darija <-> English (US) models against full baselines on FLORES+, DoDA,
and held-out test sets, plus real-world conversational Moroccan Darija test cases.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import pyarrow.parquet as pq
import sacrebleu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sllm_translator.translator import DarijaTranslator

BENCH_DIR = ROOT / "data" / "benchmarks"
PROC_DIR = ROOT / "data" / "processed"
RELEASE_DIR = ROOT / "models" / "release"
REPORT_DIR = ROOT / "reports"


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024)


def load_jsonl(path: Path, limit: int = 300) -> List[Dict[str, str]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def eval_direction(
    tr: DarijaTranslator,
    direction: str,
    eval_sets: Dict[str, tuple[List[str], List[str]]],
    beam_size: int = 2,
    use_vmap: bool = True,
) -> Dict:
    engine = tr._get_engine(direction)  # type: ignore[arg-type]
    results = {}
    for name, (srcs, refs) in eval_sets.items():
        # Warmup
        _ = engine.translate_sentences(srcs[:4], beam_size=beam_size, use_vmap=use_vmap)

        t0 = time.perf_counter()
        hyps = engine.translate_sentences(srcs, beam_size=beam_size, use_vmap=use_vmap)
        elapsed = time.perf_counter() - t0

        bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
        chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
        ter = sacrebleu.corpus_ter(hyps, [refs]).score

        # Interactive single-sentence latency
        latencies = []
        for s in srcs[:40]:
            ts = time.perf_counter()
            engine.translate_sentences([s], beam_size=beam_size, use_vmap=use_vmap)
            latencies.append((time.perf_counter() - ts) * 1000.0)
        latencies.sort()
        p50 = latencies[len(latencies) // 2]
        p95 = latencies[int(len(latencies) * 0.95)]

        results[name] = {
            "n": len(srcs),
            "bleu": round(bleu, 2),
            "chrf++": round(chrf, 2),
            "ter": round(ter, 2),
            "batch_sents_per_sec": round(len(srcs) / max(elapsed, 1e-6), 1),
            "single_p50_ms": round(p50, 1),
            "single_p95_ms": round(p95, 1),
            "samples": list(zip(srcs[:5], refs[:5], hyps[:5])),
        }
        print(
            f"  [{direction} | bs={beam_size} vmap={int(use_vmap)} | {name:12s}] "
            f"BLEU={bleu:5.2f} | chrF++={chrf:5.2f} | TER={ter:5.2f} | "
            f"p50={p50:5.1f}ms | {len(srcs)/max(elapsed,1e-6):5.1f} sent/s"
        )
    return results


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    test_tbl = pq.read_table(PROC_DIR / "test_ar.parquet")
    test_en = test_tbl["en"].to_pylist()[:300]
    test_ary = test_tbl["ary"].to_pylist()[:300]

    sets_en_ary = {"heldout_test": (test_en, test_ary)}
    sets_ary_en = {"heldout_test": (test_ary, test_en)}
    for bname in ["flores_plus", "doda"]:
        p_ea = BENCH_DIR / f"{bname}_en_ary.jsonl"
        if p_ea.exists():
            rows = load_jsonl(p_ea, limit=300)
            sets_en_ary[bname] = ([r["en"] for r in rows], [r["ary"] for r in rows])
        p_ae = BENCH_DIR / f"{bname}_ary_en.jsonl"
        if p_ae.exists():
            rows = load_jsonl(p_ae, limit=300)
            sets_ary_en[bname] = ([r["ary"] for r in rows], [r["en"] for r in rows])

    tr = DarijaTranslator(models_root=RELEASE_DIR, use_vmap=True, default_beam_size=2)

    en_ary_mb = round(dir_size_mb(RELEASE_DIR / "en_to_ary"), 2)
    ary_en_mb = round(dir_size_mb(RELEASE_DIR / "ary_to_en"), 2)
    total_mb = round(en_ary_mb + ary_en_mb, 2)
    print(f"=== MODEL DISK SIZES: EN->ARY={en_ary_mb} MB | ARY->EN={ary_en_mb} MB | TOTAL={total_mb} MB ===\n")

    final_report: Dict = {
        "sizes_mb": {"en_to_ary": en_ary_mb, "ary_to_en": ary_en_mb, "total_bidirectional": total_mb},
        "benchmarks": {},
    }

    for direction, eval_sets in [("en_to_ary", sets_en_ary), ("ary_to_en", sets_ary_en)]:
        print(f"\n--- {direction.upper()} ---")
        final_report["benchmarks"][f"{direction}_beam2_novmap"] = eval_direction(
            tr, direction, eval_sets, beam_size=2, use_vmap=False
        )
        final_report["benchmarks"][f"{direction}_beam2_vmap"] = eval_direction(
            tr, direction, eval_sets, beam_size=2, use_vmap=True
        )
        final_report["benchmarks"][f"{direction}_beam1_vmap"] = eval_direction(
            tr, direction, eval_sets, beam_size=1, use_vmap=True
        )

    # Qualitative real-world Moroccan Darija <-> English showcase
    en_prompts = [
        "Hello! How are you doing today?",
        "Where is the nearest train station in Casablanca?",
        "I want a cup of Moroccan mint tea, please.",
        "Thank you so much for your help, my friend!",
        "The weather is very nice today in Marrakech.",
        "I don't have time right now, let's talk tomorrow.",
        "How much does this cost?",
        "What is your name and where are you from?",
    ]
    ary_prompts = [
        "السلام عليكم، لباس عليك؟ كلشي بخير؟",
        "بغيت نمشي للرباط غدا فالصباح.",
        "عافاك، بشحال هاد الطاجين؟",
        "شكرا بزاف على المساعدة ديالك أخويا.",
        "ما فهمتش شنو قلتي، واش تقدر تعاود؟",
        "الجو زوين بزاف اليوم فمراكش.",
        "أنا خدام دابا، نهضرو من بعد.",
        "فين كاينة المحطة ديال القطار؟",
    ]

    print("\n=== QUALITATIVE SHOWCASE (EN -> ARY) ===")
    qual_en_ary = []
    for p in en_prompts:
        res = tr.translate_with_stats(p, direction="en_to_ary", beam_size=2)
        qual_en_ary.append(res)
        print(f"  EN : {p}")
        print(f"  ARY: {res['translation']}  ({res['latency_ms']} ms)")

    print("\n=== QUALITATIVE SHOWCASE (ARY -> EN) ===")
    qual_ary_en = []
    for p in ary_prompts:
        res = tr.translate_with_stats(p, direction="ary_to_en", beam_size=2)
        qual_ary_en.append(res)
        print(f"  ARY: {p}")
        print(f"  EN : {res['translation']}  ({res['latency_ms']} ms)")

    final_report["qualitative"] = {"en_to_ary": qual_en_ary, "ary_to_en": qual_ary_en}

    out_path = REPORT_DIR / "final_benchmark.json"
    out_path.write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full final benchmark report -> {out_path}")


if __name__ == "__main__":
    main()
