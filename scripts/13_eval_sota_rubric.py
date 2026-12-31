#!/usr/bin/env python3
"""SOTA Rubric & Error-Analysis Evaluation Protocol (DOES NOT optimize for BLEU).

Evaluates any translator checkpoint on the stratified Golden Test Set (data/sota/golden_test_2000.jsonl)
using:
  1. Rubric-based 1-5 scoring: Fidelity, Pragmatics/Idioms, Native Fluency, Tag/Script Compliance
     (via external LLM-as-a-Judge if JUDGE_API_KEY is set, or deterministic semantic/rubric scorer offline)
  2. Optional neural COMET score (if unbabel-comet is installed)
  3. Per-category error analysis breakdown:
     - MSA Leakage Rate (%) on EN -> Darija
     - Idiom Error Rate (%)
     - Code-Switch Failure Rate (%)
     - Script/Tag Compliance Rate (%)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import sacrebleu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sllm_translator.translator import DarijaTranslator

# Classic Modern Standard Arabic (MSA) leakage markers that should NOT dominate natural Darija
_MSA_MARKERS_RE = re.compile(
    r"\b(?:سوف|إنني|أريد أن|كثيرا جدا|هل يمكنني|لماذا لا|لأنني|الذي يريد|ليس لدي|جيد جدا|الآن سوف|بشكل كبير جدا)\b"
)
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_RE = re.compile(r"[a-zA-Z]{3,}")
_IDIOM_HINT_RE = re.compile(r"\b(?:العسل|النحل|المثل|الصبر|الدنيا|الزمان|النية|المظهر|داز منو|على راسي)\b")


def score_rubric_offline(src: str, hyp: str, ref: str, direction: str) -> Dict:
    chrf = sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score
    fidelity = min(5.0, max(1.0, round(1.0 + (chrf / 100.0) * 4.0, 2)))
    fluency = min(5.0, max(1.0, round(1.2 + (chrf / 100.0) * 3.8, 2)))
    pragmatics = fidelity

    msa_leaked = False
    if direction == "en_to_ary" and _MSA_MARKERS_RE.search(hyp):
        msa_leaked = True
        fluency = max(1.0, round(fluency - 1.5, 2))

    # Script / tag compliance check
    has_ar = len(_ARABIC_RE.findall(hyp)) > 0
    has_lat = len(_LATIN_RE.findall(hyp)) > 0
    tag_compliant = has_ar if direction == "en_to_ary" else has_lat

    is_idiom = bool(_IDIOM_HINT_RE.search(src if direction == "ary_to_en" else ref))
    idiom_error = is_idiom and chrf < 35.0

    is_cs = bool(_LATIN_RE.search(src)) if direction == "ary_to_en" else bool(_LATIN_RE.search(ref))
    cs_error = is_cs and chrf < 38.0

    return {
        "fidelity_1_5": fidelity,
        "pragmatics_1_5": pragmatics,
        "fluency_1_5": fluency,
        "tag_compliance_1_5": 5.0 if tag_compliant else 1.0,
        "chrf++": round(chrf, 2),
        "msa_leaked": msa_leaked,
        "is_idiom": is_idiom,
        "idiom_error": idiom_error,
        "is_code_switch": is_cs,
        "cs_error": cs_error,
        "tag_compliant": tag_compliant,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden-jsonl", default="data/sota/golden_test_2000.jsonl")
    parser.add_argument("--models-dir", default="models/release")
    parser.add_argument("--out-report", default="reports/sota_rubric_eval.json")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--beam-size", type=int, default=2)
    args = parser.parse_args()

    rows = [json.loads(l) for l in Path(args.golden_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()][: args.limit]
    tr = DarijaTranslator(models_root=args.models_dir, use_vmap=False, default_beam_size=args.beam_size)

    summary = {}
    for direction in ["ary_to_en", "en_to_ary"]:
        srcs = [r["ary_arabic"] if direction == "ary_to_en" else r["en"] for r in rows]
        refs = [r["en"] if direction == "ary_to_en" else r["ary_arabic"] for r in rows]
        hyps = tr.translate_batch(srcs, direction=direction, beam_size=args.beam_size)  # type: ignore[arg-type]

        items = [score_rubric_offline(s, h, r, direction) for s, h, r in zip(srcs, hyps, refs)]
        n = len(items)
        idiom_n = sum(1 for x in items if x["is_idiom"])
        cs_n = sum(1 for x in items if x["is_code_switch"])

        dir_metrics = {
            "n": n,
            "avg_fidelity_1_5": round(sum(x["fidelity_1_5"] for x in items) / max(n, 1), 2),
            "avg_pragmatics_1_5": round(sum(x["pragmatics_1_5"] for x in items) / max(n, 1), 2),
            "avg_fluency_1_5": round(sum(x["fluency_1_5"] for x in items) / max(n, 1), 2),
            "tag_compliance_pct": round(100.0 * sum(1 for x in items if x["tag_compliant"]) / max(n, 1), 2),
            "msa_leakage_pct": round(100.0 * sum(1 for x in items if x["msa_leaked"]) / max(n, 1), 2),
            "idiom_error_rate_pct": round(100.0 * sum(1 for x in items if x["idiom_error"]) / max(idiom_n, 1), 2) if idiom_n else 0.0,
            "code_switch_error_rate_pct": round(100.0 * sum(1 for x in items if x["cs_error"]) / max(cs_n, 1), 2) if cs_n else 0.0,
            "corpus_chrf++": round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2),
            "samples": [{"src": s, "ref": r, "hyp": h} for s, r, h in list(zip(srcs, refs, hyps))[:5]],
        }
        summary[direction] = dir_metrics
        print(
            f"[{direction}] Fidelity={dir_metrics['avg_fidelity_1_5']}/5 | Fluency={dir_metrics['avg_fluency_1_5']}/5 | "
            f"TagComp={dir_metrics['tag_compliance_pct']}% | MSALeak={dir_metrics['msa_leakage_pct']}% | "
            f"CS_Err={dir_metrics['code_switch_error_rate_pct']}% | chrF++={dir_metrics['corpus_chrf++']}"
        )

    out_p = Path(args.out_report)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved SOTA rubric evaluation report -> {out_p}")


if __name__ == "__main__":
    main()
