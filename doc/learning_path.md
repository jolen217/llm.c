# llm.c Learning Path

A guided path for digesting the llm.c repo on a Mac M2 (CPU-only, 8GB RAM).

## Phase 1: Build and Verify

- [ ] Build the CPU version: `make train_gpt2`
- [ ] Generate PyTorch reference data: `python train_gpt2.py`
- [ ] Run the CPU test: `make test_gpt2`
- [ ] Download starter data: `bash dev/download_starter_pack.sh`
- [ ] Run a CPU training loop: `./train_gpt2`

## Phase 2: Read the C Reference Implementation

- [ ] Read `train_gpt2.c` top to bottom (~1200 lines) — the entire GPT-2 forward/backward in plain C
- [ ] Read `llmc/dataloader.h` — how training data is loaded
- [ ] Read `train_gpt2.py` — the PyTorch reference, compare side-by-side with `train_gpt2.c`

## Phase 3: Understand the CUDA Version

- [ ] Read `train_gpt2.cu` — GPU training implementation, note differences from the C version
- [ ] Read `llmc/cuda_common.h` — CUDA wrappers, precision mode, error checking
- [ ] Read `llmc/cuda_utils.cuh` — warp reductions, memory management
- [ ] Skim the layer kernels: `encoder.cuh`, `layernorm.cuh`, `matmul.cuh`, `attention.cuh`

## Phase 4: Study Kernel Evolution (Pick One Layer)

Pick a layer (e.g., layernorm) and trace from naive to optimized:

- [ ] Re-read the C version in `train_gpt2.c` (naive loops)
- [ ] Read `dev/cuda/layernorm_forward.cu` — multiple kernel versions, naive → optimized
- [ ] Read `dev/cuda/layernorm_backward.cu` — backward pass kernels
- [ ] Read `llmc/layernorm.cuh` — the final production kernel
- [ ] Repeat for another layer (e.g., attention or matmul)

## Phase 5: Infrastructure and Distributed Training

- [ ] Read `llmc/utils.h` — error-checked I/O wrappers
- [ ] Read `llmc/schedulers.h`, `llmc/sampler.h`, `llmc/tokenizer.h`
- [ ] Read `llmc/zero.h` — multi-GPU sharding
- [ ] Browse `scripts/` — multi-GPU and multi-node training scripts
- [ ] Browse `dev/eval/` — model export and evaluation pipeline

## Notes

- CPU training is slow but fully functional for the 124M model
- 8GB RAM is sufficient for the 124M model; larger models may be tight
- CUDA code can't run on Apple Silicon but is readable as the same algorithms with GPU parallelization
- Each `dev/cuda/*.cu` file has compile/run instructions in its header comment
