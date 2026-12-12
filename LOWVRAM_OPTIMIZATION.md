# Low-VRAM Optimization Notes — Krea 2

This document records the changes that made the standalone Krea 2 generation path practical on a low-end Windows GPU system. It is intended as an engineering reference for future model ports, especially a possible return to MiniMax-H3 FL2VA.

It documents changes actually made in this Krea 2 project, not a generic optimization checklist. The MiniMax-H3 section separates architectural facts from techniques that still need investigation.

## 1. Reference hardware and environment

- GPU: NVIDIA GeForce GTX 1650, 4 GB VRAM.
- System memory: 16 GB (15.9 GB reported usable).
- OS: Windows.
- Python environment: `wan_312_triton32`.
- Python: 3.12.12.
- PyTorch: 2.9.0+cu126.
- Triton: 3.2.0.

The goal was not to make the whole model resident in VRAM. The goal was to keep the GPU fed while controlling host RAM, avoiding repeated allocation/deallocation, and moving only bounded pieces of model data at a time.

## 2. Main performance changes

### 2.1 Keep latents on the GPU between denoising steps

**Files:** `krea_debug.py`, `engine/krea_dit.py`

The production denoising path was changed to pass CUDA latent tensors directly between steps.

Previously, the path performed a CUDA → CPU/NumPy → CUDA round-trip around the DiT stack. That transfer was removed:

- `benchmark_dit_stack` accepts/returns CUDA tensors in the production path.
- NumPy input remains supported for diagnostic use.
- The scheduler and LoRA interface were left unchanged.

**Why it matters:** every denoising step operates on the same evolving latent. Copying that latent to host memory and back adds transfer and conversion overhead without helping the computation.

### 2.2 Cache the GGUF reader and tensor metadata across steps

**File:** `engine/krea_dit.py`

The following are retained and reused across denoising steps:

- GGUF reader.
- 28-block map.
- Tensor index.

The reader is released after the final denoising step through `release_krea_dit_reader()`.

**Why it matters:** reopening the file and rebuilding tensor lookup structures for every step repeats host-side work and can increase I/O pressure. The cache lifetime is deliberately the denoising run, rather than an unbounded permanent cache.

### 2.3 Dequantize projection weights in bounded row tiles

**File:** `engine/krea_dit.py`

Large projection matrices are processed in bounded row tiles (128 rows), rather than fully expanding an entire quantized matrix into host RAM and then transferring the expanded matrix to the GPU.

- Q4_K uses a dedicated CUDA decoder: `_decode_krea_q4k_cuda()`.
- Q5_K and other quantization types use bounded `gguf.dequantize()` row tiles, transferring each tile to CUDA.
- The Q4_K CUDA decoder is checked once against `gguf.dequantize()` on a real Q4_K tensor. A mismatch raises an error; a successful check logs:
  `[Q4_K] CUDA decoder parity against real GGUF tensor: PASS`.

**Why it matters:** peak memory is controlled by tile size instead of the full expanded weight matrix. The Q4_K path also avoids a full CPU dequantization followed by a large host-to-device copy.

**Important:** retain the real-tensor parity check when changing the CUDA decoder. A fast decoder is not useful if its numerical layout or block interpretation is wrong.

### 2.4 Remove synchronization and validation from the inner block loop

**File:** `engine/krea_dit.py`

- Removed per-block CUDA synchronizations.
- Removed per-block finite-value checks.
- Retained final finite validation.

**Why it matters:** synchronizing after every block prevents the CPU from queuing work efficiently and can expose GPU execution latency as host-side stalls. Repeated validation also adds overhead. The final validation remains as a safety check.

### 2.5 Avoid clearing CUDA and Python caches after every step

**File:** `krea_debug.py`

Removed per-step calls to:

- `torch.cuda.empty_cache()`
- `gc.collect()`

The CUDA cache is cleared once after the final denoising step, after releasing the GGUF reader and before VAE decode.

**Why it matters:** repeatedly emptying caches during a multi-step run defeats allocator reuse and introduces avoidable allocation churn. Cleanup belongs at a stage boundary, not in the hot loop.

### 2.6 Trim the Windows working set at controlled block intervals

**File:** `engine/krea_dit.py`

A Windows working-set trim helper, `trim_krea_working_set()`, uses `psapi.EmptyWorkingSet`.

It is called:
- Every configured `trim_block` completed DiT blocks.
- At block 28, even if the configured interval does not land exactly there.

The log reports the trim result and RAM before/after, for example:
`[TRIM] block=... working_set=PASS ram_before_mib=... ram_after_mib=...`

The trim interval is configurable; the production default used in the tested path was 7.

This operation targets the process working set. It does **not** clear the CUDA cache, discard the GGUF reader cache, or change the Q4_K decode path.

**Why it matters:** it gives Windows opportunities to reclaim cached/resident pages during long block-by-block execution without repeatedly dismantling the model's useful application-level caches.

### 2.7 Keep text-encoder GPU offload configurable in settings

**Files:** `management/settings.py`, `krea_text_encoder.py`

The Qwen text encoder's llama.cpp GPU layer count is configured in settings, not exposed as a UI control:

```python
QWEN_TEXT_ENCODER_N_GPU_LAYERS = 35
```

The encoder reads this value and applies it to `llama_model_default_params()` when the parameter is supported.

**Why it matters:** hardware-specific offload can be tuned without cluttering the generation UI or hardcoding the value inside the encoder implementation.

## 3. What was deliberately preserved

The optimization work did not redesign the generation algorithm.

- Scheduler behavior was preserved.
- LoRA interface was preserved.
- User-controlled step count was preserved; no fixed step limit was introduced.
- Final finite-value validation remains.
- `debug.py` remains a diagnostic frontend and is not imported by the production app.
- No intermediate latent or `.pt` debug files are written.
- The VAE was not replaced with a different implementation as part of these DiT optimizations.

## 4. Observed results on the reference system

These are user-run measurements, not synthetic estimates.

| Workload | Observed result |
|---|---:|
| 512×288, 6 steps | 6:21 total |
| 1280×720, 6 steps | 10:04 total |
| 1280×720, 8 steps | In progress when these notes were written; ETA reported at 12–13 minutes |
| RAM during 1280×720, 8-step run | 10.3 / 15.9 GB |

The VAE decode was also reported as very quick in the full-resolution run. No separate VAE optimization is claimed here.

The 1280×720, 8-step run had not yet produced a confirmed final elapsed time at the time of writing. Do not record its ETA as a completed benchmark.

## 5. Reusable principles for other low-VRAM DiT projects

These are the strongest candidates to investigate when porting another DiT:

1. **Keep evolving latents on-device.** Avoid CPU/NumPy round-trips between denoising steps.
2. **Keep model-file readers and tensor indexes alive for the full denoising run.** Avoid reopening and rescanning weights every step.
3. **Bound weight expansion.** Dequantize and transfer tiles rather than materializing full expanded matrices in host RAM.
4. **Validate custom quantized kernels against the reference implementation.** Use real checkpoint tensors and fail loudly on mismatch.
5. **Avoid per-block synchronization.** Synchronize only where results are actually required.
6. **Do not empty allocator caches in the hot loop.** Clean up at explicit stage boundaries.
7. **Separate host working-set management from CUDA allocator management.** They solve different memory problems.
8. **Make hardware-specific offload configurable in settings.** Keep tuning controls out of the user-facing generation UI unless they are genuine user workflow options.
9. **Measure each pipeline stage.** Text encoding, DiT denoising, video VAE, and audio VAE have different bottlenecks.

These techniques are not guaranteed to transfer unchanged. Tensor layouts, quantization formats, attention implementations, and execution schedules must be checked against each model.

## 6. MiniMax-H3 FL2VA: architecture and possible transfer

MiniMax-H3 FL2VA is a **joint audio-video diffusion transformer (DiT)**. It is not a conventional video-only UNet. The FL2VA task partition supports text-to-audio-video (`t2va`) and first/last-frame-conditioned audio-video generation (`fl2va`). The model denoises video and audio latents jointly.

The released H3 system has task-specific DiT partitions:
- `FL2VA`: text and optional first/last frame conditioning.
- `Ref2VA`: multimodal reference conditioning (images, video, and/or audio).

The shared pipeline components include a Qwen3-VL text/vision encoder, video VAE, and audio VAE. Published implementation descriptions identify a large joint video/audio transformer, with a 52-block configuration in the vLLM-Omni recipe. Confirm the exact checkpoint/configuration used by the local implementation before relying on those dimensions.

### Candidate Krea techniques to investigate in H3

| Krea technique | H3 relevance | Caution |
|---|---|---|
| Persistent GGUF reader/index cache | Potentially useful if H3 uses a similar streamed weight reader | H3 checkpoint format and loader may differ |
| Bounded row-tile dequantization | Highly relevant if weights are quantized and expanded on CPU | Must match H3 tensor packing and quantization format |
| CUDA-resident latent handoff | Strong candidate for joint video/audio latent state | Preserve both modality states and scheduler semantics |
| Remove per-block synchronization | Strong candidate if the current H3 loop synchronizes each block | Keep synchronization where host decisions require it |
| Avoid per-step cache clearing | Strong candidate for multi-step denoising | Verify memory reuse does not cause peak-memory growth |
| Windows working-set trimming | Worth testing for host-RAM pressure | Measure whether it helps; do not assume it improves throughput |
| Configurable Qwen GPU layers | Directly relevant to the shared Qwen3-VL encoder if llama.cpp is used | Depends on the actual encoder backend and offload support |

### H3-specific work that Krea does not solve automatically

- Joint audio/video token packing and sequence lengths.
- H3's attention implementation and memory behavior.
- Its video and audio latent shapes, patchification, and positional encoding.
- H3-specific quantization support and tensor layouts.
- Video VAE and audio VAE memory/runtime.
- Correct flow-matching scheduler behavior and modality-specific schedules.
- The memory cost of the Qwen3-VL encoder.

Do not blindly transplant Krea's Q4_K decoder, tile dimensions, or block-trim interval into H3. First identify H3's actual quantization format, tensor reader, execution loop, and memory profile. Then port one optimization at a time and compare output parity and timings.

## 7. Suggested H3 investigation order

1. Capture a short baseline with per-stage timings and peak host RAM/VRAM.
2. Trace one denoising step and identify every latent CPU/GPU transfer.
3. Check whether the model reader, tensor map, and quantized weights are reloaded or rebuilt per step.
4. Identify any per-block synchronization, finite checks, cache clearing, or garbage collection.
5. Determine the exact quantization formats and whether full matrices are expanded on the CPU.
6. Implement a small, parity-tested tile path before changing the full model.
7. Test Windows working-set trimming separately from CUDA cache behavior.
8. Re-run the same prompt, dimensions, and step count after each change; compare output validity, stage time, peak RAM, and peak VRAM.

## 8. Sources and implementation record

The Krea implementation details above are recorded from the project's optimization changes and user-run tests. H3 architecture references:

- MiniMax official model repository: https://github.com/MiniMax-AI/MiniMax-H3
- vLLM-Omni MiniMax-H3 recipe: https://github.com/vllm-project/recipes/blob/main/models/MiniMaxAI/MiniMax-H3.yaml
- AMD's H3 architecture overview: https://www.amd.com/en/developer/resources/technical-articles/2026/day-0-support-for-minimax-h3-on-amd-gpus.html

This document is a technical record, not a claim that the Krea optimizations have already been ported to or validated on MiniMax-H3.
