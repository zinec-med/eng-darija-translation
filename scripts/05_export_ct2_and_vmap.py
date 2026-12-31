#!/usr/bin/env python3
"""Export trained compact MarianMT models (EN->ARY & ARY->EN) to CTranslate2 INT8
with production lexical shortlists (vmap.txt) for insanely fast CPU inference.

Verifies exact disk size (targeting 30-60 MB total for the full bidirectional bundle).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import pyarrow.parquet as pq
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024)


def build_lexical_shortlist(
    model_dir: Path,
    direction: str,
    out_vmap_path: Path,
    sample_rows: int = 150000,
    top_k_per_src: int = 60,
    top_global_tgt: int = 200,
) -> None:
    """Build a CTranslate2 lexical shortlist (vmap.txt) from parallel co-occurrences.

    Standard Bergamot / Marian / CTranslate2 optimization: restricts output softmax
    projection at each decoding step to candidate target subwords aligned with the
    source sentence, accelerating CPU decoding by 1.5x-3x with negligible quality drop.
    """
    sp_src = spm.SentencePieceProcessor(model_file=str(model_dir / "source.spm"))
    sp_tgt = spm.SentencePieceProcessor(model_file=str(model_dir / "target.spm"))
    with (model_dir / "vocab.json").open("r", encoding="utf-8") as f:
        vocab: Dict[str, int] = json.load(f)

    tbl = pq.read_table(PROC_DIR / "train_ar.parquet", columns=["en", "ary"])
    en_list = tbl["en"].to_pylist()[:sample_rows]
    ary_list = tbl["ary"].to_pylist()[:sample_rows]
    src_list = en_list if direction == "en_to_ary" else ary_list
    tgt_list = ary_list if direction == "en_to_ary" else en_list

    cooc: Dict[str, Counter[str]] = defaultdict(Counter)
    tgt_freq: Counter[str] = Counter()

    print(f"[{direction}] Building lexical shortlist from {len(src_list):,} parallel pairs...")
    for s, t in zip(src_list, tgt_list):
        s_toks = set(sp_src.encode(s, out_type=str))
        t_toks = [tok for tok in sp_tgt.encode(t, out_type=str) if tok in vocab]
        if not s_toks or not t_toks:
            continue
        tgt_freq.update(t_toks)
        t_set = set(t_toks)
        for st in s_toks:
            if st in vocab:
                cooc[st].update(t_set)

    global_top = [tok for tok, _ in tgt_freq.most_common(top_global_tgt)]
    lines: List[str] = []
    # Empty key line = always-included global frequent tokens
    lines.append("\t" + " ".join(global_top))

    for st, counter in cooc.items():
        if not st or "\t" in st or " " in st:
            continue
        top_t = [tok for tok, _ in counter.most_common(top_k_per_src) if tok and " " not in tok and "\t" not in tok]
        if top_t:
            lines.append(f"{st}\t{' '.join(top_t)}")

    out_vmap_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[{direction}] Saved lexical shortlist ({len(lines):,} entries, {out_vmap_path.stat().st_size / 1024:.1f} KB) -> {out_vmap_path}")


def export_direction(trained_dir: Path, release_dir: Path, direction: str) -> Dict:
    release_dir.mkdir(parents=True, exist_ok=True)
    ct2_bin = Path(sys.executable).parent / "ct2-transformers-converter"
    cmd = [
        str(ct2_bin),
        "--model", str(trained_dir),
        "--output_dir", str(release_dir),
        "--quantization", "int8",
        "--force",
    ]
    print(f"[{direction}] Converting {trained_dir} -> CTranslate2 INT8 ({release_dir})...")
    subprocess.run(cmd, check=True)

    # Copy pruned SentencePiece tokenizers & metadata
    for fn in ["source.spm", "target.spm", "prune_meta.json"]:
        src_f = trained_dir / fn
        if src_f.exists():
            shutil.copy2(src_f, release_dir / fn)

    # Build lexical shortlist (vmap.txt)
    build_lexical_shortlist(trained_dir, direction, release_dir / "vmap.txt")

    size_mb = round(dir_size_mb(release_dir), 2)
    model_bin_mb = round((release_dir / "model.bin").stat().st_size / (1024 * 1024), 2)
    print(f"[{direction}] Release dir size: {size_mb} MB (model.bin={model_bin_mb} MB)")
    return {"direction": direction, "release_dir": str(release_dir), "total_mb": size_mb, "model_bin_mb": model_bin_mb}


def main() -> None:
    results = []
    for direction in ["en_to_ary", "ary_to_en"]:
        trained_dir = ROOT / "models" / "trained" / direction
        release_dir = ROOT / "models" / "release" / direction
        if trained_dir.exists():
            results.append(export_direction(trained_dir, release_dir, direction))
        else:
            print(f"SKIP {direction}: {trained_dir} does not exist yet.")

    if results:
        total_mb = round(sum(r["total_mb"] for r in results), 2)
        summary = {"models": results, "combined_bidirectional_mb": total_mb}
        print("\n=== RELEASE BUNDLE SIZE SUMMARY ===")
        print(json.dumps(summary, indent=2))
        (ROOT / "reports" / "release_size.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
