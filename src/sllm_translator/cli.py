"""Command-line interface for Moroccan Darija (Arabic script) <-> English (US) translator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .translator import DarijaTranslator


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="sllm-translate",
        description="Ultra-fast compact CPU Moroccan Darija (الدارجة المغربية) <-> English (US) translator",
    )
    parser.add_argument("text", nargs="?", help="Text to translate (omit for interactive REPL or stdin)")
    parser.add_argument(
        "-d",
        "--direction",
        choices=["auto", "en_to_ary", "ary_to_en"],
        default="auto",
        help="Translation direction (default: auto-detect)",
    )
    parser.add_argument("--models-dir", default="models/release", help="Path to CTranslate2 INT8 models directory")
    parser.add_argument("--beam-size", type=int, default=2, help="Beam size (1=fastest, 2=balanced, 4=highest quality)")
    parser.add_argument("--no-vmap", action="store_true", help="Disable lexical shortlist")
    parser.add_argument("--json", action="store_true", help="Output JSON with direction and latency_ms")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    if not models_dir.exists():
        # Try relative to repo root
        repo_models = Path(__file__).resolve().parent.parent.parent / "models" / "release"
        if repo_models.exists():
            models_dir = repo_models

    translator = DarijaTranslator(
        models_root=models_dir,
        use_vmap=not args.no_vmap,
        default_beam_size=args.beam_size,
    )

    if args.text:
        res = translator.translate_with_stats(args.text, direction=args.direction)
        if args.json:
            print(json.dumps(res, ensure_ascii=False))
        else:
            print(res["translation"])
        return

    if not sys.stdin.isatty():
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            print(translator.translate(line, direction=args.direction))
        return

    # Interactive REPL
    print("🇲🇦 sllm-translate | Moroccan Darija <-> English (US) | Type 'quit' to exit")
    translator.preload()
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text or text.lower() in ("quit", "exit"):
            break
        res = translator.translate_with_stats(text, direction=args.direction)
        print(f"[{res['direction']} | {res['latency_ms']} ms] {res['translation']}")


if __name__ == "__main__":
    main()
