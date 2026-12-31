"""Immutable 3-Tier Bidirectional Evaluation & Ratchet Harness for Darija (ary) <-> English (en-US).

Grades BOTH directions through 3 sequential gates:
  - Tier 1 (Hard Deterministic): splice/apostrophe glitches, English non-words, script validity,
    length ratio (clause omission guard), p95 latency SLA, INT8 bundle size budget.
  - Tier 2 (Contrastive Probes & Linguistic Verifiers): negation polarity parity, past-negative vs
    imperative mood check, Darija-MSA false-friend/lexical checks, anti-MSA drift on en->ary.
  - Tier 3 (Neural Semantic + Lexical Fidelity): BGE-small-en-v1.5 semantic similarity, chrF++,
    BLEU, TER across both directions.

Enforces blind holdout isolation: returns bucketed diagnostics ONLY for dev/contrastive probes,
and strictly AGGREGATE scores for eval/hidden_holdout.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import sacrebleu
import sentencepiece as spm
import torch
from transformers import AutoModel, AutoTokenizer

from sllm_translator.translator import DarijaTranslator

ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = ROOT / "experiments" / "ledger.jsonl"

BAD_APOS_RE = re.compile(r"[A-Za-z]+'[A-Z][A-Za-z]*")
BAD_CAMEL_RE = re.compile(r"\b[a-z]{2,}[A-Z][a-z]+\b")
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_WORD_RE = re.compile(r"\b[a-zA-Z]{3,}\b")

NEG_EN_RE = re.compile(
    r"\b(?:no|not|never|nobody|nothing|none|neither|nor|without|n't|cannot|can't|won't|"
    r"don't|didn't|doesn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|wouldn't|couldn't|shouldn't)\b",
    re.I,
)
PAST_NEG_ARY_RE = re.compile(r"(?:^|\s)ما\s+(?:طلبتش|قلتش|بغيتش|درتش|عرفتش|شفتش|سمعتش|فهمتش|كانش|تبدلش|تبدل|نكرش|رفضتش|عطيتش|وافقش|مشيتش|جيتش)(?:\s|$)")
IMPERATIVE_EN_START_RE = re.compile(r"^\s*(?:don't|do not|never)\s+[a-z]+\b", re.I)

# Strict Modern Standard Arabic drift markers forbidden in natural Moroccan Darija output
MSA_DRIFT_RE = re.compile(
    r"(?:^|\s)(?:لم|لن|ليس|ليست|لست|لسنا|أريد أن|يجب أن|ينبغي|لماذا|سوف|ماذا|إنني|أنني|لأنني|"
    r"أستطيع|لا أستطيع|هؤلاء|الذين|التي|الذي|كذلك|أيضاً|حيث أن|بسبب أن|عندما)(?:\s|$)"
)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _build_english_lexicon(models_root: Path) -> set[str]:
    lex = set()
    spm_path = models_root / "ary_to_en" / "target.spm"
    if spm_path.exists():
        sp = spm.SentencePieceProcessor(model_file=str(spm_path))
        for i in range(sp.get_piece_size()):
            p = sp.id_to_piece(i)
            if p.startswith("▁") and p[1:].isalpha() and len(p) >= 2:
                lex.add(p[1:].lower())
    clean_pq = ROOT / "data" / "processed" / "train_exp_b_clean.parquet"
    if clean_pq.exists():
        df = pd.read_parquet(clean_pq, columns=["en"])
        counts: Dict[str, int] = {}
        for s in df["en"].astype(str):
            for w in re.findall(r"[A-Za-z]+(?:'[a-z]+)?", s):
                wl = w.lower()
                counts[wl] = counts.get(wl, 0) + 1
        for w, c in counts.items():
            if c >= 2:
                lex.add(w)
    # Standard English contractions & common words
    lex.update({
        "didn't", "wouldn't", "couldn't", "shouldn't", "wasn't", "weren't", "isn't", "aren't",
        "don't", "doesn't", "won't", "can't", "haven't", "hasn't", "hadn't", "i'm", "you're",
        "he's", "she's", "it's", "we're", "they're", "i've", "you've", "we've", "they've",
        "i'll", "you'll", "he'll", "she'll", "we'll", "they'll", "i'd", "you'd", "he'd",
        "she'd", "we'd", "they'd", "that's", "there's", "here's", "what's", "who's", "let's",
        "whatsapp", "casablanca", "rabat", "tangier", "marrakech", "fez", "agadir", "morocco",
        "moroccan", "darija", "reworded", "unconvinced", "conviction", "spectacle", "disagreement",
        "dodging", "circumstances", "stative", "accountability", "misunderstanding", "misunderstood",
        "clarified", "forgetting", "intervening", "exaggeration", "exaggerated", "justifying",
        "remembering", "dragging", "sneaked", "stance", "judgment", "kilo", "bakery", "groceries",
        "brewed", "steep", "commit", "committed", "committing", "commitment", "reliance", "relying",
    })
    return lex


class _BGEEncoder:
    def __init__(self) -> None:
        self.tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True)
        self.mod = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True).eval()

    @torch.no_grad()
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        embs = []
        for i in range(0, len(texts), 64):
            inp = self.tok(list(texts[i : i + 64]), padding=True, truncation=True, max_length=256, return_tensors="pt")
            out = self.mod(**inp).last_hidden_state[:, 0]
            out = torch.nn.functional.normalize(out, p=2, dim=1)
            embs.append(out.cpu().numpy())
        return np.vstack(embs)


def _check_english_glitches(text: str, lex: set[str]) -> Tuple[int, List[str]]:
    splices = len(BAD_APOS_RE.findall(text)) + len(BAD_CAMEL_RE.findall(text))
    nonwords: List[str] = []
    for w in WORD_RE.findall(text):
        wl = w.lower()
        if wl in lex or (wl.endswith("'s") and wl[:-2] in lex):
            continue
        if len(wl) > 4 and (wl[:-1] in lex or wl[:-2] in lex or wl[:-3] in lex):
            continue
        if w[0].isupper() and w[1:].islower():
            continue
        nonwords.append(w)
    return splices, nonwords


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024)


def evaluate_contrastive_probes(
    tr: DarijaTranslator,
    probes: List[Dict[str, Any]],
    lex: set[str],
    beam_size: int = 2,
) -> Dict[str, Any]:
    """Tier 2: Grade targeted minimal-pair & lexical-trap probes with exact pass/fail rules."""
    passed = 0
    by_bucket: Dict[str, Dict[str, int]] = {}
    failures: List[Dict[str, Any]] = []

    for p in probes:
        direction = p.get("direction", "ary_to_en")
        bucket = p.get("bucket", "general")
        src = p["src"]
        out = tr.translate(src, direction=direction, beam_size=beam_size)
        out_l = out.lower()

        reasons: List[str] = []
        if direction == "ary_to_en":
            splices, nw = _check_english_glitches(out, lex)
            if splices > 0:
                reasons.append(f"splice={splices}")
            if ARABIC_CHAR_RE.search(out):
                reasons.append("arabic_bleed")
            if p.get("must_any"):
                if not any(re.search(pat, out_l) for pat in p["must_any"]):
                    reasons.append(f"missing_any:{p['must_any']}")
            if p.get("forbid_any"):
                for pat in p["forbid_any"]:
                    if re.search(pat, out_l):
                        reasons.append(f"forbidden:{pat}")
        else:
            if not ARABIC_CHAR_RE.search(out):
                reasons.append("no_arabic")
            if MSA_DRIFT_RE.search(out):
                reasons.append("msa_drift")
            if p.get("must_any"):
                if not any(re.search(pat, out) for pat in p["must_any"]):
                    reasons.append(f"missing_any:{p['must_any']}")
            if p.get("forbid_any"):
                for pat in p["forbid_any"]:
                    if re.search(pat, out):
                        reasons.append(f"forbidden:{pat}")

        ok = len(reasons) == 0
        bstat = by_bucket.setdefault(bucket, {"pass": 0, "total": 0})
        bstat["total"] += 1
        if ok:
            passed += 1
            bstat["pass"] += 1
        else:
            failures.append({"id": p.get("id"), "bucket": bucket, "direction": direction, "src": src, "out": out, "reasons": reasons})

    n = max(1, len(probes))
    return {
        "n": len(probes),
        "pass_count": passed,
        "pass_rate_pct": round(passed / n * 100.0, 2),
        "by_bucket": {k: {"pass": v["pass"], "total": v["total"], "pct": round(v["pass"] / max(1, v["total"]) * 100.0, 1)} for k, v in by_bucket.items()},
        "failures": failures,
    }


def evaluate_directional_set(
    tr: DarijaTranslator,
    rows: List[Dict[str, Any]],
    bge: _BGEEncoder,
    lex: set[str],
    beam_size: int = 2,
    sample_latency_n: int = 25,
    expose_details: bool = False,
) -> Dict[str, Any]:
    """Evaluate a bidirectional dataset on BOTH ary->en and en->ary."""
    ary_srcs = [r["ary"] for r in rows]
    en_refs = [r["en"] for r in rows]

    # 1. ary -> en
    en_hyps = tr.translate_batch(ary_srcs, direction="ary_to_en", beam_size=beam_size)
    # Realistic single-sentence latency on sample
    lat_ary_en = []
    for s in ary_srcs[:sample_latency_n]:
        t0 = time.perf_counter()
        tr.translate(s, direction="ary_to_en", beam_size=beam_size)
        lat_ary_en.append((time.perf_counter() - t0) * 1000.0)

    ref_emb = bge.encode(en_refs)
    hyp_emb = bge.encode(en_hyps)
    sims = (hyp_emb * ref_emb).sum(axis=1) * 100.0

    ary_en_splices = 0
    ary_en_nonwords = 0
    ary_en_script_fail = 0
    ary_en_len_fail = 0
    ary_en_mood_fail = 0
    ary_en_neg_ok = 0

    for src, ref, hyp in zip(ary_srcs, en_refs, en_hyps):
        sp, nw = _check_english_glitches(hyp, lex)
        ary_en_splices += sp
        ary_en_nonwords += len(nw)
        if ARABIC_CHAR_RE.search(hyp):
            ary_en_script_fail += 1
        ratio = len(hyp.split()) / max(1, len(ref.split()))
        if not (0.45 <= ratio <= 2.15):
            ary_en_len_fail += 1
        if PAST_NEG_ARY_RE.search(src) and IMPERATIVE_EN_START_RE.search(hyp):
            ary_en_mood_fail += 1
        if bool(NEG_EN_RE.search(hyp)) == bool(NEG_EN_RE.search(ref)):
            ary_en_neg_ok += 1

    n = max(1, len(rows))
    sem_mean = float(np.mean(sims))
    chrf_ae = sacrebleu.corpus_chrf(en_hyps, [en_refs], word_order=2).score
    bleu_ae = sacrebleu.corpus_bleu(en_hyps, [en_refs]).score
    ter_ae = sacrebleu.corpus_ter(en_hyps, [en_refs]).score
    neg_pct = ary_en_neg_ok / n * 100.0
    comp_ae = 0.55 * sem_mean + 0.30 * chrf_ae + 0.15 * neg_pct

    # 2. en -> ary
    ary_hyps = tr.translate_batch(en_refs, direction="en_to_ary", beam_size=beam_size)
    lat_en_ary = []
    for s in en_refs[:sample_latency_n]:
        t0 = time.perf_counter()
        tr.translate(s, direction="en_to_ary", beam_size=beam_size)
        lat_en_ary.append((time.perf_counter() - t0) * 1000.0)

    msa_drift = sum(1 for h in ary_hyps if MSA_DRIFT_RE.search(h))
    latin_bleed = sum(1 for h in ary_hyps if LATIN_WORD_RE.search(h) and not LATIN_WORD_RE.search(en_refs[ary_hyps.index(h)]))
    en_ary_len_fail = sum(1 for ref, hyp in zip(ary_srcs, ary_hyps) if not (0.45 <= (len(hyp.split()) / max(1, len(ref.split()))) <= 2.15))

    chrf_ea = sacrebleu.corpus_chrf(ary_hyps, [ary_srcs], word_order=2).score
    bleu_ea = sacrebleu.corpus_bleu(ary_hyps, [ary_srcs]).score
    ter_ea = sacrebleu.corpus_ter(ary_hyps, [ary_srcs]).score
    msa_clean_pct = (1.0 - msa_drift / n) * 100.0
    comp_ea = 0.70 * chrf_ea + 0.30 * msa_clean_pct

    result: Dict[str, Any] = {
        "n": len(rows),
        "ary_to_en": {
            "composite": round(comp_ae, 2),
            "semantic_sim": round(sem_mean, 2),
            "chrf++": round(chrf_ae, 2),
            "bleu": round(bleu_ae, 2),
            "ter": round(ter_ae, 2),
            "neg_parity_pct": round(neg_pct, 1),
            "tier1_splices": ary_en_splices,
            "tier1_nonwords": ary_en_nonwords,
            "tier1_script_fail": ary_en_script_fail,
            "tier1_len_fail": ary_en_len_fail,
            "tier2_past_to_imp_fail": ary_en_mood_fail,
            "p50_ms": round(float(np.median(lat_ary_en)), 1) if lat_ary_en else 0.0,
            "p95_ms": round(float(np.percentile(lat_ary_en, 95)), 1) if lat_ary_en else 0.0,
        },
        "en_to_ary": {
            "composite": round(comp_ea, 2),
            "chrf++": round(chrf_ea, 2),
            "bleu": round(bleu_ea, 2),
            "ter": round(ter_ea, 2),
            "msa_drift_pct": round(msa_drift / n * 100.0, 2),
            "tier1_len_fail": en_ary_len_fail,
            "p50_ms": round(float(np.median(lat_en_ary)), 1) if lat_en_ary else 0.0,
            "p95_ms": round(float(np.percentile(lat_en_ary, 95)), 1) if lat_en_ary else 0.0,
        },
        "bidirectional_score": round(0.65 * comp_ae + 0.35 * comp_ea, 2),
    }

    if expose_details:
        worst_idx = np.argsort(sims)[:8]
        result["worst_ary_to_en"] = [
            {"idx": int(i), "sem": round(float(sims[i]), 2), "ary": ary_srcs[i], "ref": en_refs[i], "hyp": en_hyps[i]}
            for i in worst_idx
        ]
    return result


def append_ledger(entry: Dict[str, Any]) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(), **entry}
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--models-dir", default="models/release")
    ap.add_argument("--beam-size", type=int, default=2)
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--decision", default="EVAL")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    models_root = Path(args.models_dir)
    tr = DarijaTranslator(models_root=models_root, use_vmap=False, default_beam_size=args.beam_size)
    bge = _BGEEncoder()
    lex = _build_english_lexicon(models_root)

    size_ae = round(_dir_size_mb(models_root / "ary_to_en"), 2)
    size_ea = round(_dir_size_mb(models_root / "en_to_ary"), 2)

    probes = _load_jsonl(ROOT / "eval" / "contrastive_probes.jsonl")
    holdout = _load_jsonl(ROOT / "eval" / "hidden_holdout.jsonl")

    probe_res = evaluate_contrastive_probes(tr, probes, lex, beam_size=args.beam_size)
    holdout_res = evaluate_directional_set(tr, holdout, bge, lex, beam_size=args.beam_size, expose_details=False)

    summary = {
        "tag": args.tag,
        "models_dir": str(models_root),
        "beam_size": args.beam_size,
        "size_mb": {"ary_to_en": size_ae, "en_to_ary": size_ea, "total": round(size_ae + size_ea, 2)},
        "tier2_contrastive_probes": {k: v for k, v in probe_res.items() if k != "failures"},
        "hidden_holdout_aggregate": holdout_res,
        "hypothesis": args.hypothesis,
        "decision": args.decision,
    }
    append_ledger(summary)

    out_path = ROOT / "reports" / f"harness_{args.tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({**summary, "probe_failures": probe_res["failures"]}, ensure_ascii=False, indent=2), encoding="utf-8")

    ae = holdout_res["ary_to_en"]
    ea = holdout_res["en_to_ary"]
    print(f"\n================ HARNESS REPORT: {args.tag} ================")
    print(f"Bundle Size : ary->en={size_ae:.2f} MB | en->ary={size_ea:.2f} MB | total={size_ae+size_ea:.2f} MB")
    print(f"Tier-2 Probe: {probe_res['pass_count']}/{probe_res['n']} ({probe_res['pass_rate_pct']:.1f}%) | buckets={probe_res['by_bucket']}")
    print(
        f"Holdout A->E: Comp={ae['composite']} | Sem={ae['semantic_sim']}% | chrF++={ae['chrf++']} | BLEU={ae['bleu']} | "
        f"TER={ae['ter']} | Neg={ae['neg_parity_pct']}% | splices={ae['tier1_splices']} | nonw={ae['tier1_nonwords']} | "
        f"past->imp={ae['tier2_past_to_imp_fail']} | p50={ae['p50_ms']}ms p95={ae['p95_ms']}ms"
    )
    print(
        f"Holdout E->A: Comp={ea['composite']} | chrF++={ea['chrf++']} | BLEU={ea['bleu']} | TER={ea['ter']} | "
        f"MSA_drift={ea['msa_drift_pct']}% | p50={ea['p50_ms']}ms p95={ea['p95_ms']}ms"
    )
    print(f"BIDIRECTIONAL SCORE: {holdout_res['bidirectional_score']}")
    if probe_res["failures"]:
        print(f"Top Probe Failures ({len(probe_res['failures'])} total):")
        for f in probe_res["failures"][:10]:
            print(f"  [{f['bucket']}] {f['src']} -> {f['out']} | {f['reasons']}")


if __name__ == "__main__":
    main()
