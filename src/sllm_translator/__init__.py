"""sllm_translator: Ultra-fast, compact (30-60 MB) CPU Moroccan Darija <-> English (US) translator."""

from .normalizer import (
    detect_language,
    is_non_translatable,
    normalize_darija,
    normalize_english,
    protect_entities,
    restore_entities,
    split_sentences,
)

__all__ = [
    "detect_language",
    "is_non_translatable",
    "normalize_darija",
    "normalize_english",
    "protect_entities",
    "restore_entities",
    "split_sentences",
]
