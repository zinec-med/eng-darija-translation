#!/usr/bin/env python3
"""Automatic multi-metric evaluator for the 100-sentence Moroccan Darija Gold Benchmark
and 10-sentence Adversarial Stress Benchmark.

Measures:
  - Neural Semantic Similarity (BAAI/bge-small-en-v1.5 cosine similarity, 0-100%)
    -> Rewards idiomatic English equivalents & penalizes semantic hallucinations
  - chrF++ (character-level n-gram F-score, primary surface metric for Darija->EN)
  - BLEU & TER
  - Negation Polarity Agreement Rate (%)
  - Per-category breakdown across all 6 categories
  - Latency breakdown (preprocessing ms vs CTranslate2 inference ms, avg / p50 / p95)

Usage:
  .venv/bin/python scripts/22_eval_darija_100_benchmark.py --tag v9_r4 --models-dir models/release
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import sacrebleu
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sllm_translator.normalizer import normalize_darija, protect_entities, split_sentences
from sllm_translator.translator import DarijaTranslator

BENCH_DIR = ROOT / "data" / "benchmarks"
REPORT_DIR = ROOT / "reports"

_NEG_RE = re.compile(
    r"\b(?:not|n't|never|no one|nobody|nothing|neither|nor|none|without|hardly|barely|no longer|cannot|can't|won't|didn't|doesn't|don't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|wouldn't|couldn't|shouldn't)\b",
    re.IGNORECASE,
)


class NeuralSemanticScorer:
    """Fast CPU neural semantic similarity scorer using BAAI/bge-small-en-v1.5."""

    def __init__(self, model_id: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).eval()

    @torch.no_grad()
    def score_pairs(self, hyps: List[str], refs: List[str], batch_size: int = 32) -> List[float]:
        def encode(texts: List[str]) -> torch.Tensor:
            embs = []
            for i in range(0, len(texts), batch_size):
                enc = self.tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt")
                out = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                embs.append(F.normalize(pooled, p=2, dim=-1))
            return torch.cat(embs, dim=0)

        eh = encode(hyps)
        er = encode(refs)
        cos = (eh * er).sum(dim=-1).clamp(min=0.0, max=1.0).tolist()
        return [round(c * 100.0, 2) for c in cos]


def negation_parity_ok(hyp: str, ref: str) -> bool:
    h_neg = len(_NEG_RE.findall(hyp))
    r_neg = len(_NEG_RE.findall(ref))
    if r_neg == 0 and h_neg == 0:
        return True
    if (r_neg > 0) != (h_neg > 0):
        return False
    return abs(h_neg - r_neg) <= 1


def evaluate_file(
    tr: DarijaTranslator,
    scorer: NeuralSemanticScorer,
    bench_path: Path,
    beam_size: int = 2,
) -> Dict:
    rows = [json.loads(l) for l in bench_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    hyps: List[str] = []
    pre_ms_list: List[float] = []
    total_ms_list: List[float] = []

    tr.preload()
    for r in rows:
        src = r["ary"]
        # Measure pure preprocessing overhead separately
        tp0 = time.perf_counter()
        prot, _ = protect_entities(src, direction="ary_to_en")
        _ = [normalize_darija(s) for s, _ in split_sentences(prot)]
        pre_ms = (time.perf_counter() - tp0) * 1000.0
        pre_ms_list.append(pre_ms)

        # Measure full uncached translation latency
        tr._translate_single_cached.cache_clear()
        t0 = time.perf_counter()
        hyp = tr.translate(src, direction="ary_to_en", beam_size=beam_size)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        total_ms_list.append(dt_ms)
        hyps.append(hyp)

    refs = [r["en"] for r in rows]
    sem_scores = scorer.score_pairs(hyps, refs)
    neg_ok = [negation_parity_ok(h, r) for h, r in zip(hyps, refs)]

    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    ter = sacrebleu.corpus_ter(hyps, [refs]).score

    # Per-category breakdown
    by_cat: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_cat[r["category"]].append(idx)

    cat_summary: Dict[str, Dict] = {}
    for cat, idxs in by_cat.items():
        c_hyps = [hyps[i] for i in idxs]
        c_refs = [refs[i] for i in idxs]
        c_sem = sum(sem_scores[i] for i in idxs) / len(idxs)
        c_neg = 100.0 * sum(1 for i in idxs if neg_ok[i]) / len(idxs)
        cat_summary[cat] = {
            "n": len(idxs),
            "semantic_sim": round(c_sem, 2),
            "chrf++": round(sacrebleu.corpus_chrf(c_hyps, [c_refs], word_order=2).score, 2),
            "bleu": round(sacrebleu.corpus_bleu(c_hyps, [c_refs]).score, 2),
            "neg_parity_pct": round(c_neg, 1),
            "avg_ms": round(sum(total_ms_list[i] for i in idxs) / len(idxs), 1),
        }

    # Composite quality score: 50% neural semantic similarity + 35% chrF++ + 15% negation parity
    mean_sem = sum(sem_scores) / len(sem_scores)
    mean_neg = 100.0 * sum(1 for x in neg_ok if x) / len(neg_ok)
    composite = 0.50 * mean_sem + 0.35 * chrf + 0.15 * mean_neg

    sorted_ms = sorted(total_ms_list)
    p95 = sorted_ms[min(len(sorted_ms) - 1, int(len(sorted_ms) * 0.95))]

    details = []
    for r, h, s_sc, nok, ms in zip(rows, hyps, sem_scores, neg_ok, total_ms_list):
        details.append({
            "id": r["id"],
            "category": r["category"],
            "ary": r["ary"],
            "ref": r["en"],
            "hyp": h,
            "semantic_sim": s_sc,
            "chrf++": round(sacrebleu.sentence_chrf(h, [r["en"]], word_order=2).score, 2),
            "neg_ok": nok,
            "latency_ms": round(ms, 1),
        })

    return {
        "n": len(rows),
        "composite_score": round(composite, 2),
        "semantic_sim": round(mean_sem, 2),
        "chrf++": round(chrf, 2),
        "bleu": round(bleu, 2),
        "ter": round(ter, 2),
        "neg_parity_pct": round(mean_neg, 1),
        "latency": {
            "avg_total_ms": round(statistics.mean(total_ms_list), 1),
            "p50_ms": round(statistics.median(total_ms_list), 1),
            "p95_ms": round(p95, 1),
            "avg_preprocess_ms": round(statistics.mean(pre_ms_list), 2),
            "avg_model_ms": round(statistics.mean(total_ms_list) - statistics.mean(pre_ms_list), 1),
        },
        "by_category": cat_summary,
        "worst_5": sorted(details, key=lambda x: x["semantic_sim"])[:5],
        "details": details,
    }


def score_predictions(
    rows: List[Dict],
    hyps: List[str],
    scorer: NeuralSemanticScorer,
    total_ms_list: List[float],
    pre_ms_list: List[float],
) -> Dict:
    refs = [r["en"] for r in rows]
    sem_scores = scorer.score_pairs(hyps, refs)
    neg_ok = [negation_parity_ok(h, r) for h, r in zip(hyps, refs)]

    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    ter = sacrebleu.corpus_ter(hyps, [refs]).score

    by_cat: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_cat[r["category"]].append(idx)

    cat_summary: Dict[str, Dict] = {}
    for cat, idxs in by_cat.items():
        c_hyps = [hyps[i] for i in idxs]
        c_refs = [refs[i] for i in idxs]
        c_sem = sum(sem_scores[i] for i in idxs) / len(idxs)
        c_neg = 100.0 * sum(1 for i in idxs if neg_ok[i]) / len(idxs)
        cat_summary[cat] = {
            "n": len(idxs),
            "semantic_sim": round(c_sem, 2),
            "chrf++": round(sacrebleu.corpus_chrf(c_hyps, [c_refs], word_order=2).score, 2),
            "bleu": round(sacrebleu.corpus_bleu(c_hyps, [c_refs]).score, 2),
            "neg_parity_pct": round(c_neg, 1),
            "avg_ms": round(sum(total_ms_list[i] for i in idxs) / len(idxs), 1),
        }

    mean_sem = sum(sem_scores) / len(sem_scores)
    mean_neg = 100.0 * sum(1 for x in neg_ok if x) / len(neg_ok)
    composite = 0.50 * mean_sem + 0.35 * chrf + 0.15 * mean_neg

    sorted_ms = sorted(total_ms_list)
    p95 = sorted_ms[min(len(sorted_ms) - 1, int(len(sorted_ms) * 0.95))]

    details = []
    for r, h, s_sc, nok, ms in zip(rows, hyps, sem_scores, neg_ok, total_ms_list):
        details.append({
            "id": r["id"],
            "category": r["category"],
            "ary": r["ary"],
            "ref": r["en"],
            "hyp": h,
            "semantic_sim": s_sc,
            "chrf++": round(sacrebleu.sentence_chrf(h, [r["en"]], word_order=2).score, 2),
            "neg_ok": nok,
            "latency_ms": round(ms, 1),
        })

    return {
        "n": len(rows),
        "composite_score": round(composite, 2),
        "semantic_sim": round(mean_sem, 2),
        "chrf++": round(chrf, 2),
        "bleu": round(bleu, 2),
        "ter": round(ter, 2),
        "neg_parity_pct": round(mean_neg, 1),
        "latency": {
            "avg_total_ms": round(statistics.mean(total_ms_list), 1),
            "p50_ms": round(statistics.median(total_ms_list), 1),
            "p95_ms": round(p95, 1),
            "avg_preprocess_ms": round(statistics.mean(pre_ms_list), 2),
            "avg_model_ms": round(statistics.mean(total_ms_list) - statistics.mean(pre_ms_list), 1),
        },
        "by_category": cat_summary,
        "worst_5": sorted(details, key=lambda x: x["semantic_sim"])[:5],
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="current")
    parser.add_argument("--models-dir", default="models/release")
    parser.add_argument("--beam-size", type=int, default=2)
    parser.add_argument("--teacher-dir", default="", help="Optional dir with stress_25_hyp.jsonl + gold_100_part{1,2}_hyp.jsonl")
    args = parser.parse_args()

    scorer = NeuralSemanticScorer()
    tr = None if args.teacher_dir else DarijaTranslator(models_root=args.models_dir, use_vmap=False, default_beam_size=args.beam_size)

    out_report: Dict[str, Dict] = {"tag": args.tag, "models_dir": args.teacher_dir or args.models_dir, "beam_size": args.beam_size}

    suites = [
        ("darija_100_gold", "darija_100_gold_benchmark.jsonl"),
        ("adversarial_10", "adversarial_10_stress.jsonl"),
        ("adversarial_15_v2", "adversarial_15_v2.jsonl"),
    ]

    teacher_hyps: Dict[str, List[str]] = {}
    if args.teacher_dir:
        td = Path(args.teacher_dir)
        g1 = [json.loads(l)["hyp"] for l in (td / "gold_100_part1_hyp.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        g2 = [json.loads(l)["hyp"] for l in (td / "gold_100_part2_hyp.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        s25 = [json.loads(l) for l in (td / "stress_25_hyp.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        teacher_hyps["darija_100_gold"] = g1 + g2
        teacher_hyps["adversarial_10"] = [r["hyp"] for r in s25 if r["suite"] == "v1"]
        teacher_hyps["adversarial_15_v2"] = [r["hyp"] for r in s25 if r["suite"] == "v2"]

    for key, fname in suites:
        p = BENCH_DIR / fname
        if not p.exists():
            continue
        if args.teacher_dir:
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            hyps = teacher_hyps[key]
            assert len(hyps) == len(rows), f"{key}: expected {len(rows)} hyps, got {len(hyps)}"
            res = score_predictions(rows, hyps, scorer, [0.0] * len(rows), [0.0] * len(rows))
        else:
            assert tr is not None
            res = evaluate_file(tr, scorer, p, beam_size=args.beam_size)
        out_report[key] = res
        lat = res["latency"]
        print(f"\n================ {key.upper()} ({args.tag}, n={res['n']}) ================")
        print(
            f"  Composite={res['composite_score']:5.2f} | SemanticSim(BGE)={res['semantic_sim']:5.2f}% | "
            f"chrF++={res['chrf++']:5.2f} | BLEU={res['bleu']:5.2f} | TER={res['ter']:5.2f} | "
            f"NegParity={res['neg_parity_pct']:5.1f}%"
        )
        if not args.teacher_dir:
            print(
                f"  Latency: avg={lat['avg_total_ms']}ms (pre={lat['avg_preprocess_ms']}ms, "
                f"model={lat['avg_model_ms']}ms) | p50={lat['p50_ms']}ms | p95={lat['p95_ms']}ms"
            )
        if key == "darija_100_gold":
            print("  Category Breakdown:")
            for cat, cs in res["by_category"].items():
                print(
                    f"    - {cat:22s} (n={cs['n']:2d}): Sem={cs['semantic_sim']:5.2f}% | "
                    f"chrF++={cs['chrf++']:5.2f} | BLEU={cs['bleu']:5.2f} | Neg={cs['neg_parity_pct']:5.1f}%"
                )
        print("  Worst 3 samples (by neural semantic similarity):")
        for w in res["worst_5"][:3]:
            print(f"    [id={w['id']:3d} {w['category']} Sem={w['semantic_sim']}% chrF={w['chrf++']}]")
            print(f"      REF: {w['ref'][:130]}")
            print(f"      HYP: {w['hyp'][:130]}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = REPORT_DIR / f"darija125_{args.tag}.json"
    out_p.write_text(json.dumps(out_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full 125-sentence report -> {out_p}")


if __name__ == "__main__":
    main()
