# Kiln

*A small LLM stack, forged from scratch*

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![CI](https://img.shields.io/badge/CI-pending-lightgrey)

## What is Kiln

Kiln is an end-to-end small language model stack written entirely from scratch in Python 3.11 and PyTorch. It avoids Hugging Face `transformers`, `tiktoken`, and `vLLM` across all core modules, reserving external libraries strictly for benchmark comparisons. Every layer of the stack—from byte-pair encoding and modern decoder blocks to paged KV caching, speculative decoding, quantization, LoRA fine-tuning, and streaming API serving—is designed to stay small, readable, and inspectable. You can read, modify, train, evaluate, and serve the entire pipeline locally on a single machine without hidden framework magic.

> **Status:** Phase 1 complete (repository scaffold, documentation, and architecture diagrams). No model code has been implemented yet.

## Feature Checklist

- [x] **Repo Scaffold & Docs** — package layout, `pyproject.toml`, `Makefile`, `LICENSE`, and architecture documentation
- [ ] **BPE Tokenizer** (`kiln/tokenizer`) — byte-pair encoding trainer, encoder, decoder, and special tokens
- [ ] **Transformer Model** (`kiln/model`) — RoPE, RMSNorm, SwiGLU, and grouped-query attention (GQA)
- [ ] **Training Pipeline** (`kiln/train`) — AdamW, cosine LR schedule, gradient accumulation, mixed precision, and checkpoints
- [ ] **Inference Engine** (`kiln/engine`) — KV cache, top-k / top-p sampling, batched generation, paged attention, and speculative decoding
- [ ] **Quantization** (`kiln/quant`) — int8 and int4 weight quantization
- [ ] **LoRA Fine-Tuning** (`kiln/lora`) — low-rank adapters, frozen base training, and weight merging
- [ ] **OpenAI-Compatible Server** (`kiln/server`) — FastAPI server with SSE streaming endpoints
- [ ] **Evals & Benchmarks** (`kiln/eval`) — perplexity, task evaluations, and throughput / latency benchmarks
- [ ] **Tests & CI** (`tests/`) — unit tests, integration tests, linting, and GitHub Actions workflow

## Architecture Diagrams

Color legend across all diagrams: **orange** = tokenizer, **purple** = model, **blue** = training, **green** = inference, **pink** = serving, **teal** = eval.

### 1. Full System Architecture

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

### 2. Training Pipeline

```mermaid
flowchart LR
    raw("Raw Text")
    bpe("BPE Tokenizer")
    shards("Token Shards")
    loader("DataLoader")
    mdl("Transformer Model")
    loss("Cross-Entropy Loss")
    opt("AdamW + Cosine LR")
    ckpt("Checkpoint Save")
    wb("W&B Logging")

    raw --> bpe
    bpe --> shards
    shards --> loader
    loader -->|"Batches"| mdl
    mdl -->|"Logits"| loss
    loss -->|"Gradients"| opt
    opt -->|"Update Weights"| mdl
    opt --> ckpt
    loss --> wb
    ckpt --> wb

    classDef io fill:#f1f3f5,stroke:#495057,stroke-width:2px,color:#1a1a1a
    classDef tokenizer fill:#ffe8cc,stroke:#d9480f,stroke-width:2px,color:#1a1a1a
    classDef model fill:#eae2ff,stroke:#6741d9,stroke-width:2px,color:#1a1a1a
    classDef training fill:#d0ebff,stroke:#1971c2,stroke-width:2px,color:#1a1a1a
    classDef eval fill:#c3fae8,stroke:#087f5b,stroke-width:2px,color:#1a1a1a

    class raw io
    class bpe,shards tokenizer
    class mdl model
    class loader,loss,opt,ckpt training
    class wb eval
```

### 3. Inference Request Lifecycle

```mermaid
flowchart LR
    req("HTTP Request")
    tok("Encode Prompt")
    sched("Request Scheduler")
    prefill("Prefill Pass")
    kv("KV Cache / Page Table")
    decode("Decode Loop")
    samp("Sampler (top-k / top-p)")
    detok("Decode Token")
    sse("SSE Stream")

    req --> tok
    tok --> sched
    sched --> prefill
    prefill --> kv
    kv --> decode
    decode -->|"Logits"| samp
    samp -->|"Next Token"| decode
    samp -->|"EOS / Done"| detok
    samp -->|"Token Delta"| detok
    detok --> sse

    classDef tokenizer fill:#ffe8cc,stroke:#d9480f,stroke-width:2px,color:#1a1a1a
    classDef model fill:#eae2ff,stroke:#6741d9,stroke-width:2px,color:#1a1a1a
    classDef inference fill:#d3f9d8,stroke:#2b8a3e,stroke-width:2px,color:#1a1a1a
    classDef serving fill:#ffdeeb,stroke:#c2255c,stroke-width:2px,color:#1a1a1a

    class tok,detok tokenizer
    class prefill,decode model
    class sched,kv,samp inference
    class req,sse serving
```

### 4. Speculative Decoding

```mermaid
flowchart LR
    ctx("Current Context")
    draft("Draft Model (proposes k tokens)")
    target("Target Model (verifies in 1 pass)")
    check("Accept / Reject Check")
    emit("Emit Accepted Tokens")
    evalm("Acceptance Rate Metrics")

    ctx --> draft
    draft -->|"k candidate tokens"| target
    target -->|"Verification logits"| check
    check -->|"Accepted + correction"| emit
    check --> evalm
    emit -->|"Repeat"| ctx

    classDef tokenizer fill:#ffe8cc,stroke:#d9480f,stroke-width:2px,color:#1a1a1a
    classDef model fill:#eae2ff,stroke:#6741d9,stroke-width:2px,color:#1a1a1a
    classDef inference fill:#d3f9d8,stroke:#2b8a3e,stroke-width:2px,color:#1a1a1a
    classDef serving fill:#ffdeeb,stroke:#c2255c,stroke-width:2px,color:#1a1a1a
    classDef eval fill:#c3fae8,stroke:#087f5b,stroke-width:2px,color:#1a1a1a

    class ctx tokenizer
    class draft,target model
    class check inference
    class emit serving
    class evalm eval
```

### 5. Transformer Block Internals

```mermaid
flowchart TD
    x_in("Input Hidden State (x)")
    norm1("RMSNorm")
    attn("GQA Attention with RoPE")
    add1("Residual Add")
    norm2("RMSNorm")
    mlp("SwiGLU MLP")
    add2("Residual Add")
    x_out("Output Hidden State")

    x_in --> norm1
    norm1 --> attn
    attn --> add1
    x_in -->|"Residual"| add1
    add1 --> norm2
    norm2 --> mlp
    mlp --> add2
    add1 -->|"Residual"| add2
    add2 --> x_out

    classDef tokenizer fill:#ffe8cc,stroke:#d9480f,stroke-width:2px,color:#1a1a1a
    classDef model fill:#eae2ff,stroke:#6741d9,stroke-width:2px,color:#1a1a1a
    classDef inference fill:#d3f9d8,stroke:#2b8a3e,stroke-width:2px,color:#1a1a1a

    class x_in tokenizer
    class norm1,attn,norm2,mlp model
    class add1,add2,x_out inference
```

## Repo Structure

```text
kiln/
├── kiln/
│   ├── __init__.py       # Package version (0.1.0)
│   ├── tokenizer/        # BPE tokenizer
│   ├── model/            # Transformer architecture (RoPE, RMSNorm, SwiGLU, GQA)
│   ├── train/            # Pretraining loop, optimizer, scheduler, checkpoints
│   ├── engine/           # KV cache, sampling, batching, paged attention, speculative decoding
│   ├── quant/            # int8 / int4 quantization
│   ├── lora/             # LoRA fine-tuning and merging
│   ├── server/           # OpenAI-compatible FastAPI server with SSE streaming
│   └── eval/             # Evaluation suites and benchmarks
├── configs/              # Training and serving configs
├── scripts/              # Utility and benchmark scripts
├── tests/                # Unit and integration tests
├── docs/
│   └── ARCHITECTURE.md   # System diagram and module overview
├── Makefile              # Common dev commands
├── pyproject.toml        # Package metadata and dependencies
├── .gitignore
├── LICENSE
└── README.md
```

## Quickstart

> Commands for training, generation, and serving become active as their corresponding phases are implemented.

### Install

```bash
make install
```

### Train a tiny model

```bash
make train-tiny
```

### Generate text

```bash
python3 -m kiln.engine --checkpoint checkpoints/tiny.pt --prompt "Once upon a time"
```

### Serve the OpenAI-compatible API

```bash
make serve
```

## Roadmap

| Phase | Module | Scope | Status |
| :---: | --- | --- | :---: |
| 1 | Scaffold & Docs | Repo layout, `pyproject.toml`, `Makefile`, `README.md`, `ARCHITECTURE.md` | Done |
| 2 | `kiln/tokenizer` | From-scratch BPE trainer, encoder, decoder, special tokens | Planned |
| 3 | `kiln/model` | Decoder-only transformer with RoPE, RMSNorm, SwiGLU, GQA | Planned |
| 4 | `kiln/train` | AdamW, cosine LR, grad accumulation, mixed precision, checkpoints, W&B | Planned |
| 5 | `kiln/engine` | KV cache, top-k / top-p, batching, paged attention, speculative decoding | Planned |
| 6 | `kiln/quant` | int8 and int4 weight quantization | Planned |
| 7 | `kiln/lora` | LoRA adapter injection, training, and merge | Planned |
| 8 | `kiln/server` | OpenAI-compatible FastAPI server with SSE streaming | Planned |
| 9 | `kiln/eval` | Perplexity, task evals, and comparison benchmarks | Planned |
| 10 | `tests/` & CI | Comprehensive test suite, lint checks, GitHub Actions CI | Planned |

## Benchmarks

External frameworks (`transformers`, `vLLM`) are used strictly in benchmark scripts for baseline comparison—never in core `kiln` code.

| Stack / Configuration | Params | Precision | Context | TTFT (ms) | Throughput (tok/s) | Peak VRAM (GB) | Val Perplexity |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Kiln (eager) | — | — | — | — | — | — | — |
| Kiln (KV cache) | — | — | — | — | — | — | — |
| Kiln (paged + batched) | — | — | — | — | — | — | — |
| Kiln (speculative) | — | — | — | — | — | — | — |
| Kiln (int8) | — | — | — | — | — | — | — |
| Kiln (int4) | — | — | — | — | — | — | — |
| Reference (`transformers`) | — | — | — | — | — | — | — |
| Reference (`vLLM`) | — | — | — | — | — | — | — |

## License

Released under the [MIT License](LICENSE).
