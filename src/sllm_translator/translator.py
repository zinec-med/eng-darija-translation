"""Ultra-fast CPU Moroccan Darija (Arabic script) <-> English (US) Translator Engine.

Powered by CTranslate2 INT8 + pruned SentencePiece Unigram LM + optional lexical shortlist (vmap).
Designed for edge/mobile/PC CPUs (~29 MB per direction, ~58 MB total bidirectional).
"""

from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import ctranslate2
import sentencepiece as spm

from .normalizer import (
    clean_english_output,
    detect_language,
    is_non_translatable,
    normalize_darija,
    normalize_english,
    protect_entities,
    restore_entities,
    split_sentences,
)

Direction = Literal["auto", "en_to_ary", "ary_to_en"]


class _DirectionEngine:
    """Single-direction CTranslate2 INT8 translation engine."""

    def __init__(
        self,
        model_dir: Path,
        intra_threads: Optional[int] = None,
        inter_threads: int = 1,
        use_vmap: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        if not (self.model_dir / "model.bin").exists():
            raise FileNotFoundError(f"CTranslate2 model.bin not found in {self.model_dir}")

        self.sp_src = spm.SentencePieceProcessor(model_file=str(self.model_dir / "source.spm"))
        self.sp_tgt = spm.SentencePieceProcessor(model_file=str(self.model_dir / "target.spm"))
        self.has_vmap = (self.model_dir / "vmap.txt").exists() and use_vmap

        self.translator = ctranslate2.Translator(
            str(self.model_dir),
            device="cpu",
            compute_type="int8",
            intra_threads=intra_threads or (os.cpu_count() or 4),
            inter_threads=inter_threads,
        )

    def translate_sentences(
        self,
        sentences: Sequence[str],
        beam_size: int = 2,
        max_decoding_length: int = 160,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 5,
        length_penalty: float = 1.05,
        coverage_penalty: float = 0.0,
        use_vmap: Optional[bool] = None,
    ) -> List[str]:
        if not sentences:
            return []
        tok_batch = [self.sp_src.encode(s, out_type=str) + ["</s>"] for s in sentences]
        max_src_len = max(len(t) for t in tok_batch)
        dyn_max_len = max(max_decoding_length, min(320, int(max_src_len * 1.9) + 32))
        vmap_flag = self.has_vmap if use_vmap is None else (use_vmap and (self.model_dir / "vmap.txt").exists())
        results = self.translator.translate_batch(
            tok_batch,
            beam_size=beam_size,
            max_decoding_length=dyn_max_len,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            length_penalty=length_penalty,
            coverage_penalty=coverage_penalty if beam_size > 1 else 0.0,
            use_vmap=vmap_flag,
            max_batch_size=32,
        )
        return [self.sp_tgt.decode(r.hypotheses[0]).strip() for r in results]


class DarijaTranslator:
    """Bidirectional Moroccan Darija (Arabic script) <-> English (US) CPU translator.

    Features:
      - Automatic language detection (English vs Arabic-script Moroccan Darija)
      - Text normalization & URL/email entity protection
      - Paragraph-preserving sentence splitting for long documents
      - LRU caching for instant repeated phrases
      - Ultra-fast CTranslate2 INT8 inference with lexical shortlist support
    """

    def __init__(
        self,
        models_root: str | Path = "models/release",
        intra_threads: Optional[int] = None,
        use_vmap: bool = False,
        default_beam_size: int = 2,
    ) -> None:
        self.models_root = Path(models_root)
        self.intra_threads = intra_threads or (os.cpu_count() or 4)
        self.use_vmap = use_vmap
        self.default_beam_size = default_beam_size
        self._engines: Dict[str, _DirectionEngine] = {}

    def _get_engine(self, direction: Literal["en_to_ary", "ary_to_en"]) -> _DirectionEngine:
        if direction not in self._engines:
            self._engines[direction] = _DirectionEngine(
                self.models_root / direction,
                intra_threads=self.intra_threads,
                use_vmap=self.use_vmap,
            )
        return self._engines[direction]

    def preload(self) -> None:
        """Load both translation directions into memory upfront."""
        for d in ("en_to_ary", "ary_to_en"):
            if (self.models_root / d / "model.bin").exists():
                self._get_engine(d)  # type: ignore[arg-type]

    @lru_cache(maxsize=4096)
    def _translate_single_cached(
        self,
        text: str,
        direction: Literal["en_to_ary", "ary_to_en"],
        beam_size: int,
    ) -> str:
        engine = self._get_engine(direction)
        return engine.translate_sentences([text], beam_size=beam_size)[0]

    def translate(
        self,
        text: str,
        direction: Direction = "auto",
        beam_size: Optional[int] = None,
        protect_urls: bool = True,
    ) -> str:
        """Translate a string between English (US) and Moroccan Darija (Arabic script)."""
        if not text or not text.strip():
            return ""

        # Instant verbatim passthrough for pure non-translatable inputs (acronyms, URLs, code, phones, numbers)
        if protect_urls and is_non_translatable(text):
            return text.strip()

        resolved_dir: Literal["en_to_ary", "ary_to_en"]
        if direction == "auto":
            detected = detect_language(text)
            resolved_dir = "ary_to_en" if detected == "ary" else "en_to_ary"
        else:
            resolved_dir = direction

        bs = beam_size if beam_size is not None else self.default_beam_size

        # Protect acronyms, brands, URLs, emails, code identifiers, and embedded non-translatables
        working_text = text
        ent_map: Dict[str, str] = {}
        if protect_urls:
            working_text, ent_map = protect_entities(working_text, direction=resolved_dir)

        parts = split_sentences(working_text)
        if not parts:
            return ""

        # Fast path for single short sentence (uses LRU cache)
        if len(parts) == 1 and parts[0][0]:
            norm = normalize_english(parts[0][0]) if resolved_dir == "en_to_ary" else normalize_darija(parts[0][0])
            out = self._translate_single_cached(norm, resolved_dir, bs)
            out = restore_entities(out, ent_map) if ent_map else out
            return clean_english_output(out) if resolved_dir == "ary_to_en" else out

        # Batched multi-sentence path preserving newlines & spacing
        non_empty_indices: List[int] = []
        non_empty_sents: List[str] = []
        for idx, (sent, _sep) in enumerate(parts):
            if sent:
                norm = normalize_english(sent) if resolved_dir == "en_to_ary" else normalize_darija(sent)
                if norm:
                    non_empty_indices.append(idx)
                    non_empty_sents.append(norm)

        engine = self._get_engine(resolved_dir)
        translated = engine.translate_sentences(non_empty_sents, beam_size=bs)

        out_map = dict(zip(non_empty_indices, translated))
        assembled: List[str] = []
        for idx, (_sent, sep) in enumerate(parts):
            assembled.append(out_map.get(idx, ""))
            assembled.append(sep)

        final_text = "".join(assembled).strip()
        final_text = restore_entities(final_text, ent_map) if ent_map else final_text
        return clean_english_output(final_text) if resolved_dir == "ary_to_en" else final_text

    def translate_batch(
        self,
        texts: Sequence[str],
        direction: Literal["en_to_ary", "ary_to_en"],
        beam_size: Optional[int] = None,
        protect_urls: bool = True,
    ) -> List[str]:
        """Fast batch translation for a list of sentences in a known direction,
        preserving acronyms, brands, URLs, emails, and non-translatables."""
        if not texts:
            return []
        bs = beam_size if beam_size is not None else self.default_beam_size
        results: List[str] = [""] * len(texts)
        to_translate_idx: List[int] = []
        to_translate_norm: List[str] = []
        ent_maps: List[Dict[str, str]] = []

        for i, t in enumerate(texts):
            if not t or not t.strip():
                results[i] = ""
                continue
            if protect_urls and is_non_translatable(t):
                results[i] = t.strip()
                continue
            working = t
            emap: Dict[str, str] = {}
            if protect_urls:
                working, emap = protect_entities(working, direction=direction)
            norm = normalize_english(working) if direction == "en_to_ary" else normalize_darija(working)
            if not norm:
                results[i] = restore_entities(working, emap) if emap else ""
                continue
            to_translate_idx.append(i)
            to_translate_norm.append(norm)
            ent_maps.append(emap)

        if to_translate_norm:
            engine = self._get_engine(direction)
            outs = engine.translate_sentences(to_translate_norm, beam_size=bs)
            for idx, out, emap in zip(to_translate_idx, outs, ent_maps):
                restored = restore_entities(out, emap) if emap else out
                results[idx] = clean_english_output(restored) if direction == "ary_to_en" else restored
        return results

    def translate_with_stats(
        self,
        text: str,
        direction: Direction = "auto",
        beam_size: Optional[int] = None,
    ) -> Dict[str, object]:
        resolved: Literal["en_to_ary", "ary_to_en"] = (
            ("ary_to_en" if detect_language(text) == "ary" else "en_to_ary")
            if direction == "auto"
            else direction
        )
        # Ensure engine is loaded before measuring pure inference latency
        self._get_engine(resolved)
        t0 = time.perf_counter()
        out = self.translate(text, direction=resolved, beam_size=beam_size)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "source": text,
            "translation": out,
            "direction": resolved,
            "latency_ms": round(dt_ms, 2),
        }
