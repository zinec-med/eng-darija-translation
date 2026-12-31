"""Automated Contamination Firewall for Moroccan Darija <-> English (US) training data.

Blocks any synthetic or curated pair that has:
  1. Exact normalized source or target match against any eval/holdout/stress set
  2. Token Jaccard overlap >= 0.55 against any eval/holdout/stress sentence
  3. BGE-small-en-v1.5 cosine similarity >= 0.85 against any eval/holdout/stress English text
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from sllm_translator.normalizer import normalize_darija, normalize_english

ROOT = Path(__file__).resolve().parent.parent

PROTECTED_EVAL_FILES = [
    ROOT / "eval" / "dev_diagnostics.jsonl",
    ROOT / "eval" / "contrastive_probes.jsonl",
    ROOT / "eval" / "hidden_holdout.jsonl",
    ROOT / "eval" / "hard_exam_set1_20.jsonl",
    ROOT / "eval" / "hard_exam_set2_20.jsonl",
    ROOT / "data" / "benchmarks" / "darija_100_gold_benchmark.jsonl",
    ROOT / "data" / "benchmarks" / "adversarial_10_stress.jsonl",
    ROOT / "data" / "benchmarks" / "adversarial_15_v2.jsonl",
    ROOT / "data" / "benchmarks" / "adversarial_20_b3_sources.jsonl",
    ROOT / "data" / "benchmarks" / "adversarial_20_b4_sources.jsonl",
    ROOT / "data" / "benchmarks" / "adversarial_20_b5_refs.jsonl",
]

_TOK_RE = re.compile(r"[\u0600-\u06FFa-zA-Z0-9]+")


def _norm_key(text: str, is_ary: bool) -> str:
    t = normalize_darija(text) if is_ary else normalize_english(text).lower()
    return " ".join(_TOK_RE.findall(t))


def _tok_set(text: str, is_ary: bool) -> Set[str]:
    return set(_norm_key(text, is_ary).split())


class ContaminationFirewall:
    """Strict n-gram + Jaccard + dense-embedding contamination guard."""

    def __init__(
        self,
        max_jaccard: float = 0.55,
        max_cosine: float = 0.85,
        use_embeddings: bool = True,
    ) -> None:
        self.max_jaccard = max_jaccard
        self.max_cosine = max_cosine
        self.use_embeddings = use_embeddings

        self.blocked_ary_keys: Set[str] = set()
        self.blocked_en_keys: Set[str] = set()
        self.blocked_ary_sets: List[Set[str]] = []
        self.blocked_en_sets: List[Set[str]] = []
        self.blocked_en_texts: List[str] = []

        for path in PROTECTED_EVAL_FILES:
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                ary = str(obj.get("ary", "")).strip()
                en = str(obj.get("en", "")).strip()
                if ary:
                    k = _norm_key(ary, is_ary=True)
                    if k:
                        self.blocked_ary_keys.add(k)
                        ts = set(k.split())
                        if len(ts) >= 4:
                            self.blocked_ary_sets.append(ts)
                if en:
                    k = _norm_key(en, is_ary=False)
                    if k:
                        self.blocked_en_keys.add(k)
                        ts = set(k.split())
                        if len(ts) >= 4:
                            self.blocked_en_sets.append(ts)
                        self.blocked_en_texts.append(en)

        self._bge_tok = None
        self._bge_mod = None
        self._blocked_en_emb: np.ndarray | None = None
        if self.use_embeddings and self.blocked_en_texts:
            self._bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True)
            self._bge_mod = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True).eval()
            self._blocked_en_emb = self._encode(self.blocked_en_texts)

    @torch.no_grad()
    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        assert self._bge_tok is not None and self._bge_mod is not None
        embs = []
        for i in range(0, len(texts), 64):
            inp = self._bge_tok(list(texts[i : i + 64]), padding=True, truncation=True, max_length=256, return_tensors="pt")
            out = self._bge_mod(**inp).last_hidden_state[:, 0]
            out = torch.nn.functional.normalize(out, p=2, dim=1)
            embs.append(out.cpu().numpy())
        return np.vstack(embs)

    def _jaccard_hit(self, tok_set: Set[str], bank: List[Set[str]]) -> bool:
        if len(tok_set) < 4:
            return False
        for b in bank:
            inter = len(tok_set & b)
            if inter == 0:
                continue
            union = len(tok_set | b)
            if union > 0 and (inter / union) >= self.max_jaccard:
                return True
        return False

    def filter_pairs(self, pairs: Sequence[Dict[str, str]]) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
        """Filter candidate {'ary', 'en'} pairs and return (clean_pairs, stats)."""
        stats = {"total": len(pairs), "exact_drop": 0, "jaccard_drop": 0, "cosine_drop": 0, "kept": 0}
        stage1: List[Dict[str, str]] = []
        for row in pairs:
            ary = str(row.get("ary", "")).strip()
            en = str(row.get("en", "")).strip()
            if not ary or not en:
                continue
            ka = _norm_key(ary, is_ary=True)
            ke = _norm_key(en, is_ary=False)
            if ka in self.blocked_ary_keys or ke in self.blocked_en_keys:
                stats["exact_drop"] += 1
                continue
            if self._jaccard_hit(set(ka.split()), self.blocked_ary_sets) or self._jaccard_hit(set(ke.split()), self.blocked_en_sets):
                stats["jaccard_drop"] += 1
                continue
            stage1.append(row)

        if not stage1 or not self.use_embeddings or self._blocked_en_emb is None:
            stats["kept"] = len(stage1)
            return stage1, stats

        cand_emb = self._encode([r["en"] for r in stage1])
        sims = cand_emb @ self._blocked_en_emb.T
        max_sims = sims.max(axis=1)
        clean: List[Dict[str, str]] = []
        for row, msim in zip(stage1, max_sims):
            if float(msim) >= self.max_cosine:
                stats["cosine_drop"] += 1
            else:
                clean.append(row)
        stats["kept"] = len(clean)
        return clean, stats
