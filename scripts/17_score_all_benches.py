#!/usr/bin/env python3
"""Unified multi-suite benchmark & score gate (used at the end of every training round).

Evaluates models/release (INT8 CPU) across ALL 5 zero-leakage suites:
  1. hard_300k_test.jsonl       (n=200 hard multi-clause sentences)
  2. custom_hard_generated.jsonl (n=30 brand-new unseen custom hard tests)
  3. drive_2m_test.jsonl        (n=200 10-domain 2M sentences)
  4. darija_12_diagnostic.jsonl (n=12 frozen regression tests)
  5. darija_200_linguistic_eval.jsonl (n=200 natural stratified sentences)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import sacrebleu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from sllm_translator.translator import DarijaTranslator
from importlib import import_module

judge_mod = import_module("07_llm_judge_pipeline")

BENCH_DIR = ROOT / "data" / "benchmarks"


def eval_suite(tr: DarijaTranslator, path: Path, limit: int, beam_size: int = 2) -> Dict:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()][:limit]
    srcs = [r["ary"] for r in rows]
    refs = [r["en"] for r in rows]

    t0 = time.perf_counter()
    hyps = tr.translate_batch(srcs, direction="ary_to_en", beam_size=beam_size)
    dt = time.perf_counter() - t0

    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    ter = sacrebleu.corpus_ter(hyps, [refs]).score

    judgments = [judge_mod.local_reference_judge(s, h, r) for s, h, r in zip(srcs, hyps, refs)]
    avg_score = sum(j["scores"]["total"] for j in judgments) / max(len(judgments), 1)
    pct = (avg_score / 25.0) * 100.0
    zero_err = sum(1 for j in judgments if j["severity"] in ("none", "minor"))

    return {
        "n": len(rows),
        "bleu": round(bleu, 2),
        "chrf++": round(chrf, 2),
        "ter": round(ter, 2),
        "judge_pct": round(pct, 2),
        "pass_minor_or_none_pct": round(100.0 * zero_err / max(len(rows), 1), 1),
        "avg_ms": round((dt / max(len(rows), 1)) * 1000.0, 1),
        "samples": list(zip(srcs[:3], refs[:3], hyps[:3])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v8")
    parser.add_argument("--models-dir", default="models/release")
    parser.add_argument("--beam-size", type=int, default=2)
    args = parser.parse_args()

    tr = DarijaTranslator(models_root=args.models_dir, use_vmap=False, default_beam_size=args.beam_size)
    tr.preload()

    suites = [
        ("hard_300k_test", BENCH_DIR / "hard_300k_test.jsonl", 200),
        ("drive_2m_test", BENCH_DIR / "drive_2m_test.jsonl", 200),
        ("long_stress_20", BENCH_DIR / "long_discourse_stress.jsonl", 20),
        ("custom_hard_30", BENCH_DIR / "custom_hard_generated.jsonl", 30),
        ("diag_12_frozen", BENCH_DIR / "darija_12_diagnostic.jsonl", 12),
        ("ling_200_nat", BENCH_DIR / "darija_200_linguistic_eval.jsonl", 200),
    ]

    report: Dict[str, Dict] = {"tag": args.tag, "suites": {}}
    print(f"\n================ ALL-BENCHMARK SCOREBOARD ({args.tag}) ================")
    for name, path, limit in suites:
        if not path.exists():
            continue
        res = eval_suite(tr, path, limit, beam_size=args.beam_size)
        report["suites"][name] = res
        print(
            f"  [{name:15s} n={res['n']:3d}] BLEU={res['bleu']:5.2f} | chrF++={res['chrf++']:5.2f} | "
            f"TER={res['ter']:5.2f} | Judge={res['judge_pct']:5.1f}% | Pass(min/none)={res['pass_minor_or_none_pct']:5.1f}% | {res['avg_ms']:5.1f}ms"
        )

    mean_judge = sum(v["judge_pct"] for v in report["suites"].values()) / max(len(report["suites"]), 1)
    report["mean_judge_pct"] = round(mean_judge, 2)
    print(f"  ---> MEAN {len(report['suites'])}-SUITE JUDGE: {mean_judge:.2f}%")

    # Print live full-pipeline output on user's 57-word 6-clause stress test (id=1 of long_discourse_stress)
    stress_p = BENCH_DIR / "long_discourse_stress.jsonl"
    if stress_p.exists():
        first = json.loads(stress_p.read_text(encoding="utf-8").splitlines()[0])
        st = tr.translate_with_stats(first["ary"], direction="ary_to_en", beam_size=args.beam_size)
        j1 = judge_mod.local_reference_judge(first["ary"], str(st["translation"]), first["en"])
        report["user_6clause_test"] = {"translation": st["translation"], "latency_ms": st["latency_ms"], "judge_total": j1["scores"]["total"]}
        print(f"\n  [USER 6-CLAUSE STRESS TEST] score={j1['scores']['total']}/25 ({j1['scores']['total']*4}%) | {st['latency_ms']}ms")
        print(f"    OUT: {st['translation']}")

    out_p = ROOT / "reports" / f"all_benches_{args.tag}.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved scoreboard -> {out_p}")


if __name__ == "__main__":
    main()
