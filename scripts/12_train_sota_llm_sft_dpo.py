#!/usr/bin/env python3
"""SOTA Bidirectional Moroccan Darija <-> US English (en-US) LLM Training Pipeline.

Two-stage GPU training pipeline for strong multilingual instruction-tuned LLMs
(default: Qwen/Qwen2.5-7B-Instruct; also supports Qwen2.5-14B, Qwen3, Gemma-2/3):
  - Stage 1 (SFT): QLoRA 4-bit NF4 supervised fine-tuning on data/sota/train_sft.jsonl
                   using explicit control tokens [SRC:...] [TGT:...] [TONE:...].
  - Stage 2 (DPO): Preference alignment on data/sota/train_dpo.jsonl explicitly penalizing
                   MSA leakage, literal idiom translation, script/tone tag mismatch,
                   and omissions/hallucinations.

Requirements (on a CUDA GPU machine, e.g. 1x A100/RTX 4090/A10G):
  pip install torch transformers peft bitsandbytes trl datasets accelerate

Usage:
  python scripts/12_train_sota_llm_sft_dpo.py --stage both --base_model Qwen/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parent.parent
SOTA_DIR = ROOT / "data" / "sota"


def load_quantized_base(model_id: str):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    return model, tokenizer


def run_sft(args: argparse.Namespace) -> Path:
    sft_out = Path(args.output_dir) / "sft_lora"
    model, tokenizer = load_quantized_base(args.base_model)

    ds_train = load_dataset("json", data_files=str(SOTA_DIR / "train_sft.jsonl"), split="train")
    ds_val = load_dataset("json", data_files=str(SOTA_DIR / "val_sft.jsonl"), split="train")

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    sft_cfg = SFTConfig(
        output_dir=str(sft_out),
        num_train_epochs=args.sft_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.sft_lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        bf16=True,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=3,
        max_length=1024,
        packing=True,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        peft_config=lora_cfg,
        args=sft_cfg,
    )
    trainer.train()
    trainer.save_model(str(sft_out))
    tokenizer.save_pretrained(str(sft_out))
    print(f"[SFT] Saved QLoRA adapter -> {sft_out}")
    return sft_out


def run_dpo(args: argparse.Namespace, sft_adapter_dir: Path) -> Path:
    dpo_out = Path(args.output_dir) / "dpo_lora"
    base_model, tokenizer = load_quantized_base(args.base_model)
    model = PeftModel.from_pretrained(base_model, str(sft_adapter_dir), is_trainable=True)

    ds_dpo = load_dataset("json", data_files=str(SOTA_DIR / "train_dpo.jsonl"), split="train")

    dpo_cfg = DPOConfig(
        output_dir=str(dpo_out),
        beta=args.dpo_beta,
        learning_rate=args.dpo_lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        per_device_train_batch_size=max(1, args.batch_size // 2),
        gradient_accumulation_steps=args.grad_accum * 2,
        num_train_epochs=args.dpo_epochs,
        bf16=True,
        loss_type="sigmoid",
        logging_steps=20,
        save_strategy="epoch",
        max_length=1024,
        max_prompt_length=512,
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # Uses implicit PEFT base weights as reference model (memory-efficient)
        processing_class=tokenizer,
        train_dataset=ds_dpo,
        args=dpo_cfg,
    )
    trainer.train()
    trainer.save_model(str(dpo_out))
    tokenizer.save_pretrained(str(dpo_out))
    print(f"[DPO] Saved aligned adapter -> {dpo_out}")
    return dpo_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output_dir", default="models/sota_llm")
    parser.add_argument("--stage", choices=["sft", "dpo", "both"], default="both")
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=32)
    parser.add_argument("--sft_lr", type=float, default=2e-4)
    parser.add_argument("--sft_epochs", type=int, default=2)
    parser.add_argument("--dpo_lr", type=float, default=5e-6)
    parser.add_argument("--dpo_beta", type=float, default=0.1)
    parser.add_argument("--dpo_epochs", type=int, default=1)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for 7B-32B QLoRA SFT+DPO. "
            "Run this script on a GPU machine (e.g. A100/RTX 4090/A10G) with data/sota/train_sft.jsonl and train_dpo.jsonl."
        )

    sft_dir = Path(args.output_dir) / "sft_lora"
    if args.stage in ("sft", "both"):
        sft_dir = run_sft(args)
    if args.stage in ("dpo", "both"):
        run_dpo(args, sft_dir)


if __name__ == "__main__":
    main()
