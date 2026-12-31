#!/usr/bin/env python3
"""LLM-as-a-Judge & Error-Taxonomy Evaluation Pipeline for Moroccan Darija -> English.

Implements:
  1. The strict Moroccan Darija -> English Judge system prompt & JSON schema.
  2. Support for external LLM judges (OpenAI-compatible / Gemini / Ollama via env vars)
     AND an offline deterministic reference+linguistic analyzer (--mode local).
  3. Aggregated error-category statistics across evaluations (pronoun, tense, negation,
     vocabulary, idiom, syntax, omission, hallucination, fluency).
  4. Human-review queue export (reports/judge_review_queue.jsonl) so ambiguous or
     judge-corrected examples are reviewed before entering fine-tuning datasets.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import sacrebleu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sllm_translator.translator import DarijaTranslator

JUDGE_SYSTEM_PROMPT = """You are an expert Moroccan Darija (ary) to English translation evaluator.

Your task is to evaluate machine translations of Moroccan Darija
and produce high-quality corrections suitable for supervised
fine-tuning of a translation model.

You must understand:
- Moroccan Darija morphology and conjugation.
- Subject, object and indirect object pronouns.
- Past, present, future and conditional tenses.
- Negation patterns (ما...ش).
- Relative clauses and subordinate clauses.
- Moroccan idioms, proverbs and colloquial expressions.
- Context-dependent vocabulary.
- Natural English grammar and fluency.

IMPORTANT RULES:

1. Evaluate meaning, not word-for-word similarity.
2. Never reward a translation that changes the subject or object.
3. Pay particular attention to who did what to whom.
4. Detect incorrect tense, person, gender and number.
5. Detect omitted information and invented information.
6. Preserve negation and conditional meaning.
7. Translate idioms by their actual meaning, not their literal words.
8. Do not penalize valid alternative English translations.
9. Do not invent context that is absent from the source.
10. If the Darija is ambiguous, explicitly identify the ambiguity.
11. Produce natural, idiomatic English.
12. Never confuse Moroccan Darija with Modern Standard Arabic.

SCORING:

Score each category from 0 to 5:

- semantic_accuracy: preservation of original meaning.
- grammar: correct tense, person, number and pronouns.
- lexical_accuracy: correct understanding of Darija vocabulary.
- completeness: preservation of all meaningful information.
- fluency: natural English expression.

Calculate:

total_score = sum of all five categories.

Severity:
- critical: completely wrong meaning or reversed participants.
- major: substantial semantic errors or missing clauses.
- moderate: noticeable grammar or lexical errors.
- minor: small fluency or stylistic issues.
- none: accurate translation.

Return ONLY valid JSON using the following schema:

{
  "source": "...",
  "model_translation": "...",
  "corrected_translation": "...",
  "scores": {
    "semantic_accuracy": 0,
    "grammar": 0,
    "lexical_accuracy": 0,
    "completeness": 0,
    "fluency": 0,
    "total": 0
  },
  "severity": "critical|major|moderate|minor|none",
  "errors": [
    {
      "category": "pronoun|tense|negation|vocabulary|idiom|syntax|omission|hallucination|fluency",
      "source_span": "...",
      "model_span": "...",
      "explanation": "...",
      "suggested_correction": "..."
    }
  ],
  "linguistic_tags": [],
  "training_recommendation": "keep|correct_and_retrain|human_review|discard"
}

Be strict, consistent and evidence-based."""

_NEG_ARY_RE = re.compile(r"\b(?:ما\s+\S+ش|ماشي|ما\S+ش|بلا ما)\b")
_NEG_EN_RE = re.compile(r"\b(?:not|n't|never|no|without|neither|nor)\b", re.IGNORECASE)
_COND_ARY_RE = re.compile(r"\b(?:إلا|إلى|كون|لو كان)\b")
_COND_EN_RE = re.compile(r"\b(?:if|would|unless|whether)\b", re.IGNORECASE)
_PRON_EN_RE = re.compile(r"\b(?:i|me|my|you|your|he|him|his|she|her|we|us|our|they|them|their)\b", re.IGNORECASE)


def call_llm_judge(
    source: str,
    model_translation: str,
    reference: Optional[str],
    api_base: str,
    api_key: str,
    model_name: str,
) -> Dict:
    """Call an OpenAI-compatible chat completions endpoint with JUDGE_SYSTEM_PROMPT."""
    user_payload = f"Moroccan Darija source:\n{source}\n\nModel English translation:\n{model_translation}"
    if reference:
        user_payload += f"\n\nReference English translation (for verification only):\n{reference}"

    body = json.dumps({
        "model": model_name,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_payload},
        ],
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return json.loads(content)


def local_reference_judge(
    source: str,
    model_translation: str,
    reference: str,
    tags: Optional[List[str]] = None,
) -> Dict:
    """Deterministic offline linguistic judge using reference chrF++ and rule-based error detectors."""
    chrf = sacrebleu.sentence_chrf(model_translation, [reference], word_order=2).score
    errors: List[Dict[str, str]] = []

    # 1. Negation polarity check
    src_negs = len(_NEG_ARY_RE.findall(source))
    ref_negs = len(_NEG_EN_RE.findall(reference))
    hyp_negs = len(_NEG_EN_RE.findall(model_translation))
    if src_negs > 0 and abs(hyp_negs - ref_negs) >= 1 and hyp_negs == 0:
        errors.append({
            "category": "negation",
            "source_span": source[:60],
            "model_span": model_translation[:60],
            "explanation": f"Source has {src_negs} Darija negation marker(s) but English output omitted negation.",
            "suggested_correction": reference,
        })

    # 2. Conditional check
    if _COND_ARY_RE.search(source) and _COND_EN_RE.search(reference) and not _COND_EN_RE.search(model_translation):
        errors.append({
            "category": "syntax",
            "source_span": source[:60],
            "model_span": model_translation[:60],
            "explanation": "Conditional clause in Darija was not preserved in English.",
            "suggested_correction": reference,
        })

    # 3. Pronoun / participant mismatch check
    ref_prons = Counter(w.lower() for w in _PRON_EN_RE.findall(reference))
    hyp_prons = Counter(w.lower() for w in _PRON_EN_RE.findall(model_translation))
    if ref_prons and sum((ref_prons - hyp_prons).values()) >= 2:
        errors.append({
            "category": "pronoun",
            "source_span": source[:60],
            "model_span": model_translation[:60],
            "explanation": f"Pronoun mismatch vs reference (ref={dict(ref_prons)}, hyp={dict(hyp_prons)}).",
            "suggested_correction": reference,
        })

    # 4. Omission / truncation check
    ref_words = len(reference.split())
    hyp_words = len(model_translation.split())
    if ref_words >= 8 and hyp_words < ref_words * 0.65:
        errors.append({
            "category": "omission",
            "source_span": source[:60],
            "model_span": model_translation[:60],
            "explanation": f"Output significantly shorter than reference ({hyp_words} vs {ref_words} words).",
            "suggested_correction": reference,
        })

    # 5. Lexical / semantic accuracy check via sentence chrF++
    if chrf < 35.0:
        errors.append({
            "category": "vocabulary" if "idiom" not in (tags or []) else "idiom",
            "source_span": source[:60],
            "model_span": model_translation[:60],
            "explanation": f"Low character-ngram semantic overlap with reference (chrF++={chrf:.1f}).",
            "suggested_correction": reference,
        })

    # Map chrF++ & error count to 0-5 sub-scores
    base = min(5, max(0, int(round(chrf / 18.0))))
    sem = max(0, min(5, base - (1 if any(e["category"] in ("negation", "pronoun") for e in errors) else 0)))
    gram = max(0, min(5, base - (1 if any(e["category"] in ("pronoun", "syntax") for e in errors) else 0)))
    lex = max(0, min(5, base - (1 if any(e["category"] in ("vocabulary", "idiom") for e in errors) else 0)))
    comp = max(0, min(5, base - (1 if any(e["category"] == "omission" for e in errors) else 0)))
    flu = max(0, min(5, base))
    total = sem + gram + lex + comp + flu

    if total <= 9:
        severity = "critical"
        rec = "correct_and_retrain"
    elif total <= 14:
        severity = "major"
        rec = "correct_and_retrain"
    elif total <= 18:
        severity = "moderate"
        rec = "human_review"
    elif total <= 22:
        severity = "minor"
        rec = "keep"
    else:
        severity = "none"
        rec = "keep"

    return {
        "source": source,
        "model_translation": model_translation,
        "corrected_translation": reference,
        "scores": {
            "semantic_accuracy": sem,
            "grammar": gram,
            "lexical_accuracy": lex,
            "completeness": comp,
            "fluency": flu,
            "total": total,
        },
        "sentence_chrf++": round(chrf, 2),
        "severity": severity,
        "errors": errors,
        "linguistic_tags": tags or [],
        "training_recommendation": rec,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", default="data/benchmarks/darija_12_diagnostic.jsonl")
    parser.add_argument("--models-dir", default="models/release")
    parser.add_argument("--out-report", default="reports/judge_eval_report.json")
    parser.add_argument("--review-queue", default="reports/judge_review_queue.jsonl")
    parser.add_argument("--mode", choices=["local", "llm"], default="local")
    parser.add_argument("--beam-size", type=int, default=3)
    parser.add_argument("--api-base", default=os.environ.get("JUDGE_API_BASE", "https://api.openai.com/v1"))
    parser.add_argument("--model-name", default=os.environ.get("JUDGE_MODEL", "gpt-4o"))
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    rows = [json.loads(l) for l in Path(args.input_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()][: args.limit]
    tr = DarijaTranslator(models_root=args.models_dir, use_vmap=False, default_beam_size=args.beam_size)

    api_key = os.environ.get("JUDGE_API_KEY", "")
    if args.mode == "llm" and not api_key:
        print("WARN: JUDGE_API_KEY not set; falling back to --mode local deterministic judge.")
        args.mode = "local"

    judgments: List[Dict] = []
    hyps: List[str] = []
    refs: List[str] = []
    severity_counts = Counter()
    error_cat_counts = Counter()
    rec_counts = Counter()

    for item in rows:
        src = item["ary"]
        ref = item["en"]
        tags = item.get("tags", [])
        res = tr.translate_with_stats(src, direction="ary_to_en", beam_size=args.beam_size)
        hyp = str(res["translation"])
        hyps.append(hyp)
        refs.append(ref)

        if args.mode == "llm":
            j = call_llm_judge(src, hyp, ref, args.api_base, api_key, args.model_name)
        else:
            j = local_reference_judge(src, hyp, ref, tags=tags)
        j["id"] = item.get("id")
        j["latency_ms"] = res["latency_ms"]
        judgments.append(j)

        severity_counts[j["severity"]] += 1
        rec_counts[j["training_recommendation"]] += 1
        for err in j.get("errors", []):
            error_cat_counts[err.get("category", "other")] += 1

    corpus_bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    corpus_chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    corpus_ter = sacrebleu.corpus_ter(hyps, [refs]).score
    avg_total = sum(j["scores"]["total"] for j in judgments) / max(len(judgments), 1)

    report = {
        "input_dataset": args.input_jsonl,
        "models_dir": args.models_dir,
        "mode": args.mode,
        "num_examples": len(judgments),
        "corpus_metrics": {
            "bleu": round(corpus_bleu, 2),
            "chrf++": round(corpus_chrf, 2),
            "ter": round(corpus_ter, 2),
            "avg_judge_score_out_of_25": round(avg_total, 2),
        },
        "severity_distribution": dict(severity_counts),
        "error_category_distribution": dict(error_cat_counts.most_common()),
        "recommendation_distribution": dict(rec_counts),
        "judgments": judgments,
    }

    out_p = Path(args.out_report)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export human-review queue (items needing correction/review)
    q_p = Path(args.review_queue)
    with q_p.open("w", encoding="utf-8") as f:
        for j in judgments:
            if j["training_recommendation"] in ("correct_and_retrain", "human_review"):
                f.write(json.dumps(j, ensure_ascii=False) + "\n")

    print(f"=== JUDGE REPORT ({args.input_jsonl}, n={len(judgments)}) ===")
    print(f"  BLEU={corpus_bleu:.2f} | chrF++={corpus_chrf:.2f} | TER={corpus_ter:.2f} | AvgJudge={avg_total:.2f}/25")
    print(f"  Severity: {dict(severity_counts)}")
    print(f"  Error Categories: {dict(error_cat_counts.most_common())}")
    print(f"  Saved report -> {out_p} | Review queue -> {q_p}")


if __name__ == "__main__":
    main()
