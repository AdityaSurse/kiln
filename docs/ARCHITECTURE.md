# Kiln Architecture

Kiln is structured as eight focused Python packages under `kiln/`, keeping every layer of a modern small language model stack explicit, readable, and independent of high-level LLM frameworks. No Hugging Face `transformers`, `tiktoken`, or `vLLM` code is used anywhere inside `kiln/`.

## Full System Architecture

```mermaid
flowchart LR
    text_in("Raw Text / Prompt")
    tok("BPE Tokenizer")
    trn("Training Pipeline")
    mdl("Transformer Model")
    lra("LoRA Fine-Tuning")
    qnt("Quantization (int8 / int4)")
    eng("Inference Engine")
    srv("FastAPI Server")
    cli("Client (SSE Stream)")
    evl("Evals and Benchmarks")

    text_in --> tok
    tok -->|"Token IDs"| mdl
    tok -->|"Token Shards"| trn
    trn -->|"Checkpoints"| mdl
    mdl <-->|"Adapters"| lra
    mdl --> qnt
    mdl --> eng
    qnt --> eng
    eng --> srv
    srv --> cli
    trn --> evl
    eng --> evl

    classDef io fill:#f1f3f5,stroke:#495057,stroke-width:2px,color:#1a1a1a
    classDef tokenizer fill:#ffe8cc,stroke:#d9480f,stroke-width:2px,color:#1a1a1a
    classDef model fill:#eae2ff,stroke:#6741d9,stroke-width:2px,color:#1a1a1a
    classDef training fill:#d0ebff,stroke:#1971c2,stroke-width:2px,color:#1a1a1a
    classDef inference fill:#d3f9d8,stroke:#2b8a3e,stroke-width:2px,color:#1a1a1a
    classDef serving fill:#ffdeeb,stroke:#c2255c,stroke-width:2px,color:#1a1a1a
    classDef eval fill:#c3fae8,stroke:#087f5b,stroke-width:2px,color:#1a1a1a

    class text_in,cli io
    class tok tokenizer
    class mdl,lra model
    class trn training
    class eng,qnt inference
    class srv serving
    class evl eval
```

## Module Overview

### `kiln/tokenizer`
Implements byte-pair encoding (BPE) from scratch, including vocabulary training on raw text corpora, special token handling (BOS, EOS, padding, chat delimiters), serialization, and fast encode/decode paths. During training it produces compact token shards consumed by the dataloader; during inference it converts incoming prompts into token IDs and streams decoded token text back to clients.

### `kiln/model`
Defines the decoder-only transformer architecture in pure PyTorch. Each block uses pre-norm RMSNorm, grouped-query attention (GQA) with rotary position embeddings (RoPE), residual connections, and a SwiGLU feed-forward network. Model hyperparameters live in simple dataclass configs so tiny CPU/MPS models and larger GPU runs share the exact same code path.

### `kiln/train`
Provides the pretraining loop and checkpointing utilities. It handles shard-backed dataloading, cross-entropy loss calculation, AdamW optimization with decoupled weight decay, cosine learning rate scheduling with warmup, gradient accumulation, automatic mixed precision, reproducible checkpoint saving/resuming, and optional Weights & Biases (`wandb`) logging.

### `kiln/engine`
Manages autoregressive generation and runtime efficiency. It evolves cleanly from a baseline KV-cached decoder with temperature, top-k, and top-p sampling to batched request scheduling, paged KV-cache memory management (page tables and block allocation), and speculative decoding where a lightweight draft model proposes `k` tokens verified in a single target pass.

### `kiln/quant`
Implements post-training int8 and int4 weight quantization directly in PyTorch. Linear layers can be converted to packed quantized weights with per-channel or per-group scales and run through dequantize-and-multiply kernels to cut checkpoint size and memory bandwidth during inference.

### `kiln/lora`
Supports parameter-efficient fine-tuning via Low-Rank Adaptation. It injects trainable low-rank `A` and `B` matrices alongside frozen base linear projections, trains only the adapter parameters using the existing training utilities, and merges learned deltas back into the base model weights for zero-overhead serving.

### `kiln/server`
Exposes an OpenAI-compatible HTTP API built with FastAPI, Pydantic, and Uvicorn. It accepts chat and completion requests, coordinates with the inference engine scheduler, and streams token deltas back to clients over Server-Sent Events (SSE) with proper stop-sequence and end-of-stream handling.

### `kiln/eval`
Collects evaluation and benchmarking harnesses used to measure quality and speed across Kiln configurations. It computes validation perplexity and downstream task metrics, and compares latency (TTFT), throughput (tokens/second), and peak VRAM against reference baselines such as Hugging Face `transformers` and `vLLM` (imported strictly in benchmark scripts, never in core `kiln` modules).

## Supporting Directories

- `configs/` — YAML/JSON configuration presets for tokenizer, model, training, and serving runs (e.g., `tiny.yaml`).
- `scripts/` — Standalone helper scripts for data preparation, checkpoint inspection, and comparative benchmarks.
- `tests/` — Unit and integration test suite covering every module from tokenization through SSE streaming.
