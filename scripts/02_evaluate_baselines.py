#!/usr/bin/env python3
"""Evaluate candidate pretrained MarianMT models on gold Moroccan Darija <-> English
benchmarks (FLORES+, MADAR, held-out test) using CTranslate2 INT8 on CPU.

Measures: BLEU, chrF++, TER, disk size (MB), CPU latency (ms/sent), throughput (sent/s),
and prints qualitative sample translations.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import ctranslate2
import pyarrow.parquet as pq
import sacrebleu
import sentencepiece as spm
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "benchmarks"
PROC_DIR = ROOT / "data" / "processed"
WORK_DIR = ROOT / "models" / "baselines"
REPORT_DIR = ROOT / "reports"


def dir_size_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / (1024 * 1024)


def load_jsonl(path: Path, limit: int = 200) -> List[Dict[str, str]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def convert_to_ct2_int8(hf_model_id: str, out_dir: Path) -> Tuple[Path, Path]:
    """Download HF MarianMT model and convert to CTranslate2 INT8."""
    ct2_dir = out_dir / "ct2_int8"
    hf_dir = out_dir / "hf"
    if not (ct2_dir / "model.bin").exists():
        hf_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=hf_model_id,
            local_dir=str(hf_dir),
            ignore_patterns=["*.h5", "*.ot", "*.msgpack", "flax_*", "tf_*"],
        )
        # Convert using ct2-transformers-converter
        ct2_bin = Path(sys.executable).parent / "ct2-transformers-converter"
        cmd = [
            str(ct2_bin),
            "--model", str(hf_dir),
            "--output_dir", str(ct2_dir),
            "--quantization", "int8",
            "--force",
        ]
        subprocess.run(cmd, check=True)
        # Copy tokenizer files into ct2_dir for self-contained deployment
        for fname in ["source.spm", "target.spm", "vocab.json", "tokenizer_config.json"]:
            src_f = hf_dir / fname
            if src_f.exists():
                shutil.copy2(src_f, ct2_dir / fname)
    return hf_dir, ct2_dir


def eval_ct2_model(
    ct2_dir: Path,
    sources: List[str],
    references: List[str],
    beam_size: int = 2,
    batch_size: int = 32,
) -> Dict:
    sp_src = spm.SentencePieceProcessor(model_file=str(ct2_dir / "source.spm"))
    sp_tgt = spm.SentencePieceProcessor(model_file=str(ct2_dir / "target.spm"))
    translator = ctranslate2.Translator(
        str(ct2_dir),
        device="cpu",
        compute_type="int8",
        intra_threads=os.cpu_count() or 4,
        inter_threads=1,
    )

    tokenized = [sp_src.encode(s, out_type=str) + ["</s>"] for s in sources]

    # Warmup
    _ = translator.translate_batch(tokenized[:4], beam_size=beam_size, max_decoding_length=128)

    t0 = time.perf_counter()
    results = translator.translate_batch(
        tokenized,
        beam_size=beam_size,
        max_batch_size=batch_size,
        max_decoding_length=160,
    )
    elapsed = time.perf_counter() - t0

    hyps = [sp_tgt.decode(r.hypotheses[0]) for r in results]

    bleu = sacrebleu.corpus_bleu(hyps, [references]).score
    chrf = sacrebleu.corpus_chrf(hyps, [references], word_order=2).score
    ter = sacrebleu.corpus_ter(hyps, [references]).score

    # Measure single-sentence latency (realistic interactive mobile/PC usage)
    single_times = []
    for tok in tokenized[:30]:
        ts = time.perf_counter()
        translator.translate_batch([tok], beam_size=beam_size, max_decoding_length=128)
        single_times.append((time.perf_counter() - ts) * 1000.0)
    single_times.sort()
    p50_ms = single_times[len(single_times) // 2]
    p95_ms = single_times[int(len(single_times) * 0.95)]

    return {
        "bleu": round(bleu, 2),
        "chrf++": round(chrf, 2),
        "ter": round(ter, 2),
        "batch_sents_per_sec": round(len(sources) / max(elapsed, 1e-6), 1),
        "single_p50_ms": round(p50_ms, 1),
        "single_p95_ms": round(p95_ms, 1),
        "ct2_size_mb": round(dir_size_mb(ct2_dir), 2),
        "samples": list(zip(sources[:5], references[:5], hyps[:5])),
    }


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Load evaluation sets
    test_tbl = pq.read_table(PROC_DIR / "test_ar.parquet")
    test_en = test_tbl["en"].to_pylist()[:200]
    test_ary = test_tbl["ary"].to_pylist()[:200]

    eval_sets_en_ary = {"heldout_test": (test_en, test_ary)}
    eval_sets_ary_en = {"heldout_test": (test_ary, test_en)}

    for bname in ["flores_plus", "madar", "doda"]:
        p_ea = BENCH_DIR / f"{bname}_en_ary.jsonl"
        if p_ea.exists():
            rows = load_jsonl(p_ea, limit=200)
            eval_sets_en_ary[bname] = ([r["en"] for r in rows], [r["ary"] for r in rows])
        p_ae = BENCH_DIR / f"{bname}_ary_en.jsonl"
        if p_ae.exists():
            rows = load_jsonl(p_ae, limit=200)
            eval_sets_ary_en[bname] = ([r["ary"] for r in rows], [r["en"] for r in rows])

    candidates = [
        ("en_to_ary", "abdeljalilELmajjodi/Terjman-Nano-v2.1"),
        ("en_to_ary", "Helsinki-NLP/opus-mt-en-ar"),
        ("ary_to_en", "Helsinki-NLP/opus-mt-ar-en"),
        ("ary_to_en", "centino00/darija-to-english"),
    ]

    report: Dict[str, Dict] = {}
    for direction, model_id in candidates:
        safe_name = model_id.replace("/", "__")
        print(f"\n================ {direction.upper()} : {model_id} ================")
        try:
            _, ct2_dir = convert_to_ct2_int8(model_id, WORK_DIR / safe_name)
        except Exception as e:
            print(f"  FAILED to download/convert {model_id}: {e}")
            continue

        eval_sets = eval_sets_en_ary if direction == "en_to_ary" else eval_sets_ary_en
        model_res: Dict[str, Dict] = {"model_id": model_id, "direction": direction}
        for set_name, (srcs, refs) in eval_sets.items():
            metrics = eval_ct2_model(ct2_dir, srcs, refs, beam_size=2)
            model_res[set_name] = metrics
            print(
                f"  [{set_name:14s}] BLEU={metrics['bleu']:5.2f} | chrF++={metrics['chrf++']:5.2f} | "
                f"TER={metrics['ter']:5.2f} | size={metrics['ct2_size_mb']}MB | "
                f"p50={metrics['single_p50_ms']}ms | {metrics['batch_sents_per_sec']} sent/s"
            )
            if set_name == "heldout_test":
                for s, r, h in metrics["samples"][:3]:
                    print(f"    SRC: {s[:90]}")
                    print(f"    REF: {r[:90]}")
                    print(f"    HYP: {h[:90]}")
        report[f"{direction}:{model_id}"] = model_res

    out_path = REPORT_DIR / "baseline_evaluation.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved baseline evaluation report to {out_path}")


if __name__ == "__main__":
    main()
