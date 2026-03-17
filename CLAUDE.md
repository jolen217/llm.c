# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

llm.c is a minimal, high-performance GPT-2/GPT-3 training implementation in pure C/CUDA. The project philosophy emphasizes simplicity and readability — complexity is only added when it provides substantial performance gains. Mainline code in the root folder is kept simple; complex experimental kernels are isolated in `dev/cuda/`.

## Build Commands

The Makefile auto-detects CUDA, OpenMP, NCCL, MPI, and cuDNN availability.

```bash
# CPU training
make train_gpt2

# GPU training (BF16, default precision)
make train_gpt2cu

# GPU training with cuDNN flash attention (~1min extra compile time)
make train_gpt2cu USE_CUDNN=1

# GPU training in FP32 (legacy)
make train_gpt2fp32cu

# Profiling build (with CUDA line info)
make profile_gpt2cu

# Override precision: PRECISION=FP32|FP16|BF16
# Override GPU arch: GPU_COMPUTE_CAPABILITY=89
# Disable OpenMP: NO_OMP=1
# Disable multi-GPU: NO_MULTI_GPU=1
```

## Testing

```bash
# Step 1: Generate reference data (requires Python with PyTorch)
python train_gpt2.py

# Step 2: Run tests
make test_gpt2       # CPU test
make test_gpt2cu     # GPU test (BF16)
make test_gpt2fp32cu # GPU test (FP32)

# Tests compare forward pass, loss, and 10 training iterations against PyTorch reference
# Reference state loaded from gpt2_124M_debug_state.bin
```

Experimental kernel tests in `dev/cuda/` — each file has compile/run instructions in its header comment. Dev tests in `dev/test/` have their own Makefile with sanitizer support.

## Data Setup

```bash
# Quick start: download pre-tokenized data + model weights
bash dev/download_starter_pack.sh

# Or prepare individual datasets
python dev/data/tinyshakespeare.py
python dev/data/fineweb.py
# Data format: binary files with 1024-byte header (magic=20240520) + uint16 tokens
```

## Architecture

**Dual implementations:** CPU reference in C (`train_gpt2.c`) and optimized GPU version in CUDA (`train_gpt2.cu`). The Python file (`train_gpt2.py`) serves as the PyTorch reference for validation.

**Core library (`llmc/`):** Header-only library included by the main training files.
- Layer kernels: `encoder.cuh`, `layernorm.cuh`, `matmul.cuh`, `attention.cuh`, `fused_classifier.cuh`, `adamw.cuh`
- Infrastructure: `dataloader.h` (distributed, glob-based), `cuda_common.h` (cudaCheck, PRECISION_MODE), `cuda_utils.cuh` (warp reductions, memory), `zero.h` (multi-GPU sharding)
- Utilities: `tokenizer.h`, `schedulers.h`, `sampler.h`, `rand.h` (matches PyTorch RNG), `mfu.h`

**Experimental kernels (`dev/cuda/`):** 25+ files with multiple kernel versions per operation, progressing from naive to optimized. Used for development and benchmarking before promoting to mainline `llmc/`.

**Multi-GPU/Multi-Node:** NCCL for multi-GPU, MPI for multi-node. Three init methods: OpenMPI, shared filesystem, TCP sockets. Training scripts in `scripts/`.

## Key Conventions

- Error-checked wrappers throughout: `cudaCheck()`, `fopenCheck()`, `freadCheck()`, etc. (defined in `llmc/utils.h` and `llmc/cuda_common.h`)
- Default precision is BF16; FP32 used for checkpoint compatibility and reference testing
- Activation recompute is supported to trade memory for compute
- IO buffer size is 32MB for device↔disk transfers
- For IDE debugging, replace `-O3` with `-g` in the Makefile
- CI runs on Linux/macOS/Windows (CPU) and ubicloud (GPU) — see `.github/workflows/`
