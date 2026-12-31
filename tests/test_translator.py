"""Unit and integration tests for sllm_translator."""

from __future__ import annotations

from pathlib import Path

import pytest

from sllm_translator.normalizer import (
    clean_english_output,
    detect_language,
    is_non_translatable,
    normalize_darija,
    normalize_english,
    protect_entities,
    restore_entities,
    split_sentences,
)

RELEASE_DIR = Path(__file__).resolve().parent.parent / "models" / "release"


def test_normalize_darija() -> None:
    assert "بز" in normalize_darija("بزاااااف")
    assert normalize_darija("السَّلامُ عَلَيْكُمْ") == "السلام عليكم"
    assert normalize_darija("کيفاش") == "كيفاش"


def test_detect_language() -> None:
    assert detect_language("السلام عليكم لباس عليك") == "ary"
    assert detect_language("شنو هو الثمن ديال GPU ف Jumia؟") == "ary"
    assert detect_language("Hello, how are you today?") == "en"
    assert detect_language("salam labas 3lik") == "ary"


def test_entity_and_acronym_protection() -> None:
    text = "Check https://atlasia.ma or email test@example.com for the PDF API on GitHub with GPU RTX 4090."
    protected, mapping = protect_entities(text, direction="en_to_ary")
    for token in ["https://atlasia.ma", "test@example.com", "PDF", "API", "GitHub", "GPU RTX 4090"]:
        assert token not in protected, f"Expected {token} to be protected in: {protected}"
    # Adjacent entities (PDF API, GPU RTX 4090) should merge into single sentinels
    assert "GPU RTX 4090" in mapping.values()
    assert "PDF API" in mapping.values()
    restored = restore_entities(protected, mapping)
    assert restored == text


def test_shouting_guard_does_not_protect_normal_english() -> None:
    protected, mapping = protect_entities("I AM NOT OK TODAY", direction="en_to_ary")
    assert not mapping, f"Shouted English words should not be treated as acronyms: {mapping}"
    assert protected == "I AM NOT OK TODAY"


def test_non_translatable_detection() -> None:
    assert is_non_translatable("https://github.com/zinec-med/sllm")
    assert is_non_translatable("GPU")
    assert is_non_translatable("+212 612-345-678")
    assert is_non_translatable("user_config_v2")
    assert is_non_translatable("123456")
    assert not is_non_translatable("Hello, how are you?")
    assert not is_non_translatable("شنو هو الثمن ديال GPU؟")


def test_split_sentences_and_long_multiclause() -> None:
    text = "Hello world. How are you?\nI am fine!"
    parts = split_sentences(text)
    assert len(parts) == 3
    assert parts[0][0] == "Hello world."
    assert parts[1][1] == "\n"

    # A 330-char multi-clause Darija sentence must stay intact as 1 segment (not chopped at commas)
    long_ary = (
        "ماشي حيت سكتّ ملي سمعتك كتقول قدّامهم بلي كلشي كان متّافق عليه، "
        "راه حتى أنا كنت عارف شكون بدّل كلامو فآخر لحظة، ولكن فضّلت نعطيك فرصة تشرح راسك قبل ما نحكم عليك، "
        "حيث اللي كيبني الثقة عام كامل يقدر يضيّعها بكلمة وحدة، وماشي كل اعتذار كيرجّع الأمور كيفما كانت، "
        "خصوصاً إلا كان الضرر وقع منين ما بقا حتى شي حد قادر يصلّح اللي تكسّر."
    )
    long_parts = split_sentences(long_ary)
    assert len(long_parts) == 1
    assert clean_english_output("I waited, But he left, And I went home.") == "I waited, but he left, and I went home."
    assert (
        clean_english_output("whenever he didn'T agree, he wouldn'T admit he couldn'T finish.")
        == "Whenever he didn't agree, he wouldn't admit he couldn't finish."
    )


@pytest.mark.skipif(not (RELEASE_DIR / "en_to_ary" / "model.bin").exists(), reason="Release models not built yet")
def test_end_to_end_translation_size_and_acronyms() -> None:
    from sllm_translator.translator import DarijaTranslator

    ary_mb = sum(f.stat().st_size for f in (RELEASE_DIR / "ary_to_en").rglob("*") if f.is_file()) / (1024 * 1024)
    en_mb = sum(f.stat().st_size for f in (RELEASE_DIR / "en_to_ary").rglob("*") if f.is_file()) / (1024 * 1024)
    total_mb = ary_mb + en_mb
    assert 20.0 <= ary_mb <= 60.0, f"Expected ary_to_en in 30-60 MB budget, got {ary_mb:.2f} MB"
    assert 20.0 <= en_mb <= 60.0, f"Expected en_to_ary in 20-60 MB budget, got {en_mb:.2f} MB"
    assert total_mb <= 70.0, f"Expected compact bidirectional bundle <= 70 MB, got {total_mb:.2f} MB"

    tr = DarijaTranslator(models_root=RELEASE_DIR, use_vmap=False, default_beam_size=2)
    ary = tr.translate("Hello, how are you?", direction="en_to_ary")
    assert ary and any("\u0600" <= ch <= "\u06FF" for ch in ary), f"Expected Arabic-script Darija, got: {ary}"

    en = tr.translate("بغيت نشرب أتاي بالنعناع عافاك.", direction="ary_to_en")
    assert en and any("a" <= ch.lower() <= "z" for ch in en), f"Expected English output, got: {en}"

    # Pure non-translatable passthrough
    assert tr.translate("https://github.com/zinec-med/sllm") == "https://github.com/zinec-med/sllm"
    assert tr.translate("ONCF") == "ONCF"

    # Mixed acronym & brand preservation in both directions and batch mode
    out_en = tr.translate("واش بصح شريتي داك GPU RTX 4090 من Jumia؟", direction="ary_to_en")
    assert "GPU RTX 4090" in out_en and "Jumia" in out_en, f"Acronym/brand lost in ARY->EN: {out_en}"

    batch_en = tr.translate_batch(["تكونيكطا معايا ف Zoom قبل ما نصيفطو ال API."], direction="ary_to_en")
    assert "Zoom" in batch_en[0] and "API" in batch_en[0], f"Batch acronym lost: {batch_en[0]}"

    out_ary = tr.translate("Send me the PDF on WhatsApp right now.", direction="en_to_ary")
    assert "PDF" in out_ary and "WhatsApp" in out_ary, f"Acronym/brand lost in EN->ARY: {out_ary}"

    # Auto-detection
    auto_res = tr.translate_with_stats("شكرا بزاف أخويا.", direction="auto")
    assert auto_res["direction"] == "ary_to_en"
    assert auto_res["translation"]
