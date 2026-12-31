"""FastAPI microservice for ultra-fast CPU Moroccan Darija <-> English (US) translation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .translator import DarijaTranslator

MODELS_DIR = os.environ.get(
    "SLLM_MODELS_DIR",
    str(Path(__file__).resolve().parent.parent.parent / "models" / "release"),
)

app = FastAPI(
    title="sllm Moroccan Darija <-> English Translator",
    description="Compact (30-60 MB) ultra-fast CPU translator powered by CTranslate2 INT8.",
    version="1.0.0",
)

_translator: Optional[DarijaTranslator] = None


def get_translator() -> DarijaTranslator:
    global _translator
    if _translator is None:
        _translator = DarijaTranslator(models_root=MODELS_DIR, use_vmap=True, default_beam_size=2)
        _translator.preload()
    return _translator


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    direction: Literal["auto", "en_to_ary", "ary_to_en"] = "auto"
    beam_size: int = Field(2, ge=1, le=5)


class BatchTranslateRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=256)
    direction: Literal["en_to_ary", "ary_to_en"]
    beam_size: int = Field(2, ge=1, le=5)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models_dir": MODELS_DIR}


@app.post("/translate")
def translate(req: TranslateRequest) -> dict:
    try:
        tr = get_translator()
        return tr.translate_with_stats(req.text, direction=req.direction, beam_size=req.beam_size)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/translate/batch")
def translate_batch(req: BatchTranslateRequest) -> dict:
    try:
        tr = get_translator()
        outputs = tr.translate_batch(req.texts, direction=req.direction, beam_size=req.beam_size)
        return {"direction": req.direction, "translations": outputs}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
