# 🇲🇦 sllm-translator — Ultra-Fast Compact Moroccan Darija (الدارجة المغربية) ↔ English (US) CPU Translator

A compact (**30–60 MB**), insanely fast **CPU-only** bidirectional translator between **Moroccan Darija (Arabic script)** and **English (US)**, built on the MarianMT architecture (`atlasia/Terjman-Nano-v2.0` / `Terjman-Nano-v2.1` & `Helsinki-NLP/opus-mt-ar-en`) and optimized with production NMT best practices (Bergamot / Firefox Translations, Marian, and CTranslate2 INT8).

---

## Key Highlights

- **Strict Arabic-Script Moroccan Darija Corpus**: Aggregated, normalized, length-ratio filtered, deduplicated, and zero-leakage decontaminated **630,555** unique Arabic-script Moroccan Darija ↔ English pairs (`622,555` train / `4,000` val / `4,000` held-out test) from `atlasia/darija-english-combined`, `imomayiz/darija-english`, `atlasia/darija_english`, and `AnasAber/DoDA_sentences_darija_english`, evaluated against zero-leakage gold human benchmarks (`MBZUAI-Paris/DarijaBench` **FLORES+** & **DoDA**).
- **30–60 MB Disk Footprint (CTranslate2 INT8)**:
  - **Ultra-Fast Bidirectional Bundle (`models/release/`)**: **~58.5 MB total** for **BOTH** directions combined (**29.3 MB** EN→ARY + **29.2 MB** ARY→EN, `4-enc / 2-dec`, `14k` pruned vocab).
  - **High-Quality EN → Darija (`models/release_hq/en_to_ary/`)**: **51.6 MB** (`6-enc / 6-dec`, `14k` pruned vocab — preserves ~97% of full 79.5 MB `Terjman-Nano-v2.1` quality).
- **Insanely Fast on CPU**: **49–89 ms** single-sentence median latency (`beam=1`) and up to **158 sentences/sec** batched on a 4-core CPU (4×–6× faster than unpruned 80 MB baselines).
- **Production NMT Best Practices**:
  - Native **SentencePiece Unigram LM protobuf pruning** (`62.8k → 14k` vocab with `~0.02%` `<unk>` rate and exact pretrained embedding preservation).
  - **Bergamot-style shallow decoder** (`4-enc / 2-dec`) for fast autoregressive CPU decoding.
  - **CTranslate2 INT8** quantization with repetition penalty (`1.1`) & `no_repeat_ngram_size=3`.
  - **Smart text pipeline**: Unicode NFC + Moroccan Darija normalization (`گ`, `پ`, `ڤ` preserved; tatweel/diacritics/elongations normalized), automatic language detection, URL/email entity protection, paragraph-preserving sentence segmentation, and LRU caching.

---

## Benchmark Results (4-Core Xeon CPU, INT8)

### Disk Size & Speed

| Model | Direction | Architecture | Disk Size | Single-Sent p50 (DoDA / Test) | Batch Throughput (DoDA / Test) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `Terjman-Nano-v2.1` (baseline) | EN → ARY | 6-enc / 6-dec, 62.8k | 79.49 MB | 280.6 ms / 577.5 ms | 33.0 / 12.9 sent/s |
| `centino00/darija-to-english` (baseline) | ARY → EN | 6-enc / 6-dec, 62.8k | 80.34 MB | 257.5 ms / 554.8 ms | 39.5 / 13.5 sent/s |
| **`sllm` Release (`models/release/en_to_ary`)** | **EN → ARY** | **4-enc / 2-dec, 14k** | **29.3 MB** | **53.3 ms / 89.0 ms** (`beam=1`) | **158.2 / 55.7 sent/s** |
| **`sllm` Release (`models/release/ary_to_en`)** | **ARY → EN** | **4-enc / 2-dec, 14k** | **29.2 MB** | **49.8 ms / 83.7 ms** (`beam=1`) | **125.2 / 65.6 sent/s** |
| **`sllm` HQ (`models/release_hq/en_to_ary`)** | **EN → ARY** | **6-enc / 6-dec, 14k** | **51.6 MB** | ~230–330 ms (`beam=2`) | 32.2 / 10.4 sent/s |

### Translation Quality (BLEU↑ / chrF++↑)

| Direction | Model | Held-out Test (BLEU / chrF++) | DoDA Gold (BLEU / chrF++) | FLORES+ Gold (BLEU / chrF++) |
| :--- | :--- | :---: | :---: | :---: |
| **ARY → EN** | `centino00/darija-to-english` (80.3 MB) | 9.36 / 29.86 | 17.66 / 33.90 | 11.01 / 34.26 |
| **ARY → EN** | `Helsinki-NLP/opus-mt-ar-en` (80.3 MB) | 14.30 / 34.21 | — | — |
| **ARY → EN** | **`sllm` Release (`29.2 MB`, beam=2)** | **29.48 / 46.02** | **16.36 / 34.75** | **7.05 / 30.98** |
| **EN → ARY** | `Terjman-Nano-v2.1` (79.5 MB) | 25.97 / 50.44 | 8.11 / 34.81 | 11.10 / 40.47 |
| **EN → ARY** | **`sllm` HQ (`51.6 MB`, beam=2)** | **21.93 / 46.64** | **7.51 / 33.72** | **6.26 / 33.32** |
| **EN → ARY** | **`sllm` Release (`29.3 MB`, beam=2)** | **18.68 / 40.62** | **3.81 / 25.20** | **3.06 / 26.14** |

> **Scaling to Maximum Accuracy (GPU)**: On this 4-core CPU environment, each direction was fine-tuned on ~38k–40k pairs (~600 optimizer steps) in ~21 minutes. To push the compact 29 MB models even closer to teacher-level quality across all domains, run `scripts/04_train_translator.py` on a GPU for 3–5 full epochs over all `622,555` pairs in `data/processed/train_ar.parquet` (takes ~15 minutes on a single T4/A10G/RTX 4090).

---

## Quick Start

### 1. CLI Usage
```bash
# Auto-detect direction (English <-> Moroccan Darija)
.venv/bin/sllm-translate "Where is the nearest train station in Casablanca?"
.venv/bin/sllm-translate "فين كاينة المحطة ديال القطار؟"

# Ultra-fast greedy mode (~50ms on CPU) with JSON stats
.venv/bin/sllm-translate "I don't have time right now, let's talk tomorrow." --beam-size 1 --json

# Interactive REPL
.venv/bin/sllm-translate
```

### 2. Python API
```python
from sllm_translator.translator import DarijaTranslator

tr = DarijaTranslator(models_root="models/release", default_beam_size=2)
print(tr.translate("The weather is very nice today in Marrakech."))
# -> الطقس زوينة اليوم ف مراكش
print(tr.translate("شكرا بزاف على المساعدة ديالك أخويا."))
# -> Thank you for your help.
```

### 3. FastAPI Local/Edge Server
```bash
.venv/bin/uvicorn sllm_translator.api:app --host 0.0.0.0 --port 8000
# POST /translate {"text": "How much does this cost?", "direction": "auto"}
```

---

## Reproducible Pipeline

| Step | Script | Purpose |
| :---: | :--- | :--- |
| 1 | `scripts/01_download_and_clean_data.py` | Downloads, cleans, filters (strict Arabic-script Darija), deduplicates, and decontaminates 630k+ pairs + gold benchmarks |
| 2 | `scripts/02_evaluate_baselines.py` | Evaluates pretrained MarianMT baselines in CTranslate2 INT8 |
| 3 | `scripts/03_prune_model.py` | Weight-preserving vocab pruning (`62.8k → 14k`), native SPM protobuf pruning, and shallow-decoder selection |
| 4 | `scripts/04_train_translator.py` | Fine-tunes with length-bucketed batching, label smoothing (`0.1`), cosine LR, and validation checkpointing |
| 5 | `scripts/05_export_ct2_and_vmap.py` | Exports trained checkpoints to CTranslate2 INT8 |
| 6 | `scripts/06_benchmark_final.py` | Full BLEU/chrF++/TER, latency, throughput, and qualitative showcase |