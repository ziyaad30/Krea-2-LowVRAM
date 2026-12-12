# Krea 2 LowVRAM — project notes

## Current scope

Start with the standalone Qwen-Image VAE used by Krea 2 Turbo. The existing
Qwen3-VL 4B text-encoder integration is already working in the user's
environment; preserve and reuse it rather than rebuilding the text encoder.

## Local model paths

The Qwen-Image VAE checkpoint is located at:

`C:\Users\User\PycharmProjects\pythonProject\models\vae\qwen_image_vae.safetensors`

The path is defined as `QWEN_IMAGE_VAE_PATH` in
`management/settings.py`. Keep machine-specific paths in that settings
module rather than scattering them through the engine.

## VAE configuration

The architecture and latent-normalization values are stored in
`engine/qwen_image_vae_config.py` as `QWEN_IMAGE_VAE_CONFIG`. A separate
downloaded `config.json` is not required.

The checkpoint is the ComfyUI Krea Qwen-Image VAE using the Wan-style 3D
architecture. The project contains a standalone port in `engine/wan_vae.py`
with no ComfyUI imports. The image path uses a 5D tensor
`[batch, channels, frames, height, width]`; a still image is one frame. The
encoder returns raw mean latents. Krea/Qwen transformer normalization is a
separate per-channel transform: `(latent - latents_mean) / latents_std`;
reverse it before passing latents to the VAE decoder.

## First milestone — VAE only

1. Load the standalone Qwen-Image VAE checkpoint with strict state-dict
   matching; do not silently accept missing or unexpected weights.
2. Run `debug.py` from PyCharm. With no arguments it opens an image picker;
   alternatively pass `--image path\to\image.png`.
3. Encode a real test image and keep latents in RAM only.
4. Decode raw VAE latents and save only the reconstructed PNG.
5. Compare reconstruction visually and numerically; record timings, CPU RAM,
   and CUDA VRAM.
6. Verify transformer normalization against the Krea pipeline before using
   these latents with the transformer.

The debug script checks that the configured normalization and inverse are
numerically reversible. This does not by itself prove the transformer uses
that convention; it must be cross-checked against Krea's pipeline.

## Current implementation status

- [x] Embedded Qwen-Image VAE configuration.
- [x] Local VAE checkpoint path.
- [x] Standalone Comfy WanVAE architecture port added.
- [x] Strict checkpoint key/shape audit mode added to reusable debug.py.
- [x] Diffusers dependency removed; no ComfyUI imports are used.
- [ ] User-run strict schema audit and image round-trip.
- [ ] Confirm normalization convention against Krea's transformer pipeline.
- [ ] Record measured timings and memory from the user's machine.

## Project constraints

- Keep diagnostics in one reusable root `debug.py`; extend it as needed.
- Keep this notes file updated with discoveries, decisions, tests, failures,
  timings, memory use, and next steps.
- Keep the project small; do not create disposable test scripts.
- Do not write intermediate latent/debug tensors to disk.
- Do not impose arbitrary fixed sampler-step limits.
- Do not modify the separate H3 project/repository.
- Clearly distinguish inspected facts from tests actually executed.

## Automatic push workflow

- Do not stop to ask the user for permission before pushing routine project
  changes. When a requested change is ready, commit/push it to the active
  project repository and branch, then fetch the changed files back and verify
  the remote contents. Ask only when an action is destructive, ambiguous, or
  requires a decision the user has not made.
- Keep the user informed about what was changed and what has or has not been
  tested; never claim a local runtime test passed unless it was actually run.

## Strict schema audit result — 2026-12-12

- User ran the updated root `debug.py` in the local Minimax-H3-Modal
  Python environment against the configured Krea VAE checkpoint.
- Actual output: checkpoint tensors=194; standalone Comfy-WanVAE model
  tensors=194; missing=0; unexpected=0; shape_mismatch=0.
- Result: `PASS_STRICT_SCHEMA`. This confirms exact checkpoint key and
  tensor-shape compatibility. It does not yet prove successful weight
  loading, numerical correctness, or image encode/decode.
- Next test: run `debug.py --roundtrip`, select a representative RGB image,
  and record strict weight-load, encode/decode, reconstruction quality,
  elapsed time, RAM, and CUDA peak memory.

## Latest VAE checkpoint inspection

- User ran the first round-trip diagnostic on the GTX 1650 with PyTorch
  2.9.1+cu126 and CUDA available.
- Checkpoint load failed before accepting any weights: 194 tensor keys,
  beginning with conv1.bias, conv1.weight, conv2.bias,
  decoder.conv1.bias. These are not a direct strict match for the
  Diffusers AutoencoderKLQwenImage state dict.
- This is a checkpoint-format/key-layout mismatch, not yet evidence of bad
  weights or an incompatible architecture. Do not loosen strict loading or
  partially load tensors.
- Next diagnostic: inspect safetensors metadata (all key names, shapes,
  dtypes), compare against the Diffusers model's expected state dict, and
  report exact-key/shape matches plus shape-compatible candidate mappings.
  Use metadata-only reads; do not load or write latent tensors. Implement the
  inspection as a mode in the single reusable root debug.py.
- Once the mapping is established from actual tensor names/shapes and source
  implementation, add an explicit deterministic key converter and retain
  strict post-conversion validation before retrying the round-trip.

## Architecture discovery from upstream source

- The checkpoint layout is Comfy's Wan-style Qwen Image VAE, not the
  Diffusers AutoencoderKLQwenImage state-dict layout.
- Upstream Comfy-Org/ComfyUI `comfy/ldm/wan/vae.py` defines `WanVAE`,
  `Encoder3d`, `Decoder3d`, `ResidualBlock`, `AttentionBlock`, `Resample`,
  and `RMS_norm`. Its module names correspond to the checkpoint structure:
  encoder.conv1/downsamples/middle/head, decoder.conv1/middle/upsamples/head,
  plus top-level conv1 and conv2.
- The source also shows the temporal resampling and causal Conv3d behaviour;
  these must be preserved in a standalone port. Do not map tensors by shape
  alone and do not use Diffusers for this checkpoint.
- Upstream reference: Comfy-Org/ComfyUI, comfy/ldm/wan/vae.py
  (master, inspected 2026-12-12).
- The standalone WanVAE port is now in engine/wan_vae.py. Its module names
  follow the inspected upstream source and it is configured with base_dim=96,
  z_dim=16, dim_mult=[1,2,4,4], and temporal downsample [False,True,True].
- debug.py now defaults to a metadata-only strict key/shape audit against this
  standalone model. It prints compact counts and a few mismatch examples.
- The loader performs the same strict key and shape audit before strict
  load_state_dict. No partial loads are permitted.
- User must run the new audit on their machine. Do not claim compatibility
  until its [RESULT] reports PASS_STRICT_SCHEMA.

## First real VAE round-trip — 2026-12-12

- User successfully loaded the actual 194-tensor checkpoint with strict
  state-dict loading: PASS; 126,892,531 parameters; load 0.99 s.
- GTX 1650 FP16 image encode completed in 2.81 s for 448x256, producing
  latent shape [1,16,1,32,56]. Latent normalization/inverse max error
  was 0.00390625.
- Decode completed in 4.083 s, but NumPy warned about invalid values during
  uint8 conversion. RGB MAE was 80.6321. Therefore the run is NOT accepted
  as a valid reconstruction; investigate non-finite decoder output and/or
  numeric range before treating VAE quality as verified.
- Updated `debug.py`: PyCharm Run with no arguments now launches the image
  picker and round-trip. `--schema-only` retains the metadata audit.
  Decoder output is checked for NaN/Inf before saving; invalid PNG output
  is refused and compact finite/range diagnostics are printed.


## VAE precision correction — 2026-12-12

- User flagged that the GTX 1650 VAE should not be run in FP16.
- The first real round-trip loaded and ran the VAE in CUDA FP16 but emitted
  a NumPy invalid-cast warning during reconstruction. FP16 numerical
  instability is now a primary suspect, not yet a proven root cause.
- Changed `load_qwen_image_vae` to use FP32 on both CUDA and CPU.
  Next PyCharm Run test should report `dtype=torch.float32` and re-check
  finite decoder output, reconstruction MAE, and peak VRAM. If FP32 exceeds
  the 4 GB VRAM budget, optimize memory separately without silently
  reverting the VAE to FP16.


## FP32 VAE image round-trip PASSED — 2026-12-12

- User confirmed the reconstructed image looks good.
- Actual GTX 1650 CUDA FP32 run: strict load PASS (126,892,531 parameters),
  load 0.633 s, encode 0.564 s, decode 0.548 s; total 1.745 s.
- Input 448x256; latent [1,16,1,32,56].
- Decoder output finite: 344064/344064; NaN=0; Inf=0.
- Reconstruction MAE=1.4944 on RGB 0..255; max absolute pixel difference=57.
- Latent normalization/inverse max error=4.76837158203125e-07.
- RAM before/after=568.7/1475.2 MB; CUDA peak allocated/reserved
  =803.0/826.0 MB.
- FP32 is the validated VAE precision on this GTX 1650. Earlier FP16 run
  had invalid pixel-cast warning and much worse reconstruction error;
  do not switch back to FP16 for this VAE.
- Next milestone: validate the Krea transformer latent normalization and
  determine the transformer input/output interface. The VAE round-trip alone
  does not yet prove end-to-end Krea 2 generation compatibility.



## Krea 2 Turbo transformer checkpoint received — 2026-12-12

- User downloaded the transformer GGUF to:
  `C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\Krea-2-Turbo-Q4_K_M.gguf`.
- Added `KREA_TRANSFORMER_GGUF_PATH` to `management/settings.py`; the existing VAE path remains unchanged.
- The GGUF has not yet been parsed or loaded. Next task is a metadata-only inventory (GGUF version, architecture metadata, tensor count, tensor names/shapes/types, block count and approximate storage by quant type) through the existing root `debug.py`, launched with PyCharm Run and without command-line arguments.
- Do not load transformer weights onto CUDA during inspection. Do not write tensor dumps or intermediate files. Keep diagnostic output compact.


## Transformer GGUF metadata inspector — 2026-12-12

- Added `KREA_TRANSFORMER_GGUF_PATH` to `management/settings.py` using the user's supplied local path.
- Extended the existing root `debug.py`: pressing Run with no arguments now performs a metadata-only GGUF inventory. Supplying an image path still runs the VAE round-trip; `--schema-only` still runs the VAE schema audit.
- Inspector uses the `gguf` Python reader in read-only mode. Tensor data is memory-mapped for metadata access; no model weights are copied to CUDA, no tensors are enumerated line-by-line, and no files are written.
- Output is intentionally compact: GGUF version, selected architecture metadata, tensor count, quantization type counts and byte totals, detected block-index range, largest detected blocks, and eight sample tensor names/shapes/types.
- Added `gguf>=0.17.0` to requirements. If unavailable in the active PyCharm interpreter, install project requirements in that interpreter.
- Pending: user-run metadata inspection. Do not infer architecture, block count, or quantization breakdown until actual GGUF output is received.


## Krea 2 Qwen Image GGUF block map — 2026-12-12

- User ran the initial read-only GGUF inventory successfully: architecture
  `qwen_image`, GGUF v3, 432 tensors, payload 6.972 GiB.
- Quantization payload: Q4_K 201 tensors (5943.4 MiB), Q5_K 63
  (1189.6 MiB), F32 167 (5.7 MiB), F16 1 (0.8 MiB).
- Tensor names reveal the block namespace is `blocks.N.*`; the previous
  generic block-name detector did not recognize it. Sample names include
  `blocks.0.attn.qknorm.knorm.scale`, `blocks.0.mod.lin`,
  `blocks.0.postnorm.scale`, and `blocks.0.prenorm.scale`.
- Updated the existing `debug.py` inspector to group the exact
  `blocks.N.*` namespace. The next no-argument PyCharm Run reports the
  exact block count/index continuity, per-block tensor counts and payload
  sizes, every tensor name/shape/type/size in the first block, categorized
  attention/normalization/modulation/feed-forward counts for that block,
  and shared tensors outside the blocks.
- Inspection remains read-only and metadata-only: no transformer weights
  are loaded to CUDA and no tensor/latent files are written.
- This report is an inventory step, not yet a complete architecture
  implementation or a verified transformer loader.


## Krea 2 transformer block inventory — runtime metadata confirmed — 2026-12-12

- User ran the updated metadata-only inspector successfully against the
  6.972 GiB Q4_K_M GGUF.
- Architecture metadata: `qwen_image`; GGUF v3; 432 tensors.
- Transformer core: exactly 28 contiguous blocks, indices 0–27, each with
  13 tensors. Blocks 0–2 are 284.8 MiB each; blocks 3–27 are 233.1 MiB
  each. Total block payload is approximately 6.6 GiB.
- Each block exposes attention projections/gate, Q/K normalization scales,
  modulation, pre/post normalization scales, and MLP gate/up/down weights.
  Representative block 0 dimensions include model width 6144, attention
  Q/K/O/gate projections 6144×6144, V/K projections 6144×1536, and MLP
  intermediate width 16384.
- Quantization: Q4_K 201 tensors / 5943.4 MiB; Q5_K 63 / 1189.6 MiB;
  F32 167 / 5.7 MiB; F16 1 / 0.8 MiB.
- There are 68 tensors outside `blocks.N`, totalling 458.4 MiB. They include
  input/output projections, timestep MLP/projection, and text-fusion
  layerwise/refiner components. The current diagnostic prints the first
  24 shared tensors as a compact sample; full shared-tensor grouping remains
  a follow-up inspection item.
- Important precision distinction from user: the transformer can use FP16
  compute/activation dtype on this GTX 1650. The VAE is separately kept in
  FP32 because FP16 caused invalid decoder output and poor reconstruction
  on this GPU. Do not generalize the VAE FP32 requirement to the transformer.
  GGUF Q4_K/Q5_K weight storage is independent of the runtime activation
  dtype; transformer compute precision must be chosen and tested separately.
- These results are metadata inspection only. No transformer weights have
  been loaded and no transformer runtime/kernel path has been tested yet.


## Transformer FP16 vs FP32 compute benchmark — 2026-12-12

- Added a real PyTorch CUDA benchmark to the reusable root `debug.py`.
  PyCharm Run with no arguments now runs the dtype benchmark. The previous
  GGUF metadata inspection remains available with `--gguf-only`; VAE
  schema and image round-trip modes remain available.
- The benchmark compares FP16 and FP32 matrix multiplication on the user's
  CUDA GPU using projection dimensions read from the actual GGUF:
  attention 6144×6144, MLP up 6144×16384, and MLP down 16384×6144.
  It tests 64- and 256-token input batches, warms up each case, reports
  median timings, peak allocated VRAM, output finiteness, FP16-vs-FP32
  numerical error, and per-case speed ratio.
- It uses synthetic matrices with the model's real dimensions. It does not
  load GGUF model weights and does not claim to predict complete generation
  speed. This isolates the GPU's FP16/FP32 compute behavior before the
  transformer implementation exists.
- The VAE remains FP32 based on the successful GTX 1650 reconstruction.
  This is not a requirement for transformer compute; transformer FP16 vs
  FP32 is now an empirical benchmark question.
- Pending: user-run PyCharm benchmark on the GTX 1650. No performance winner
  is assumed until the measured output is returned.


### Follow-up dtype timing validation

- The first GTX 1650 run showed FP32 faster than FP16 in all six synthetic GEMM cases (FP32 advantage 5.7×–9.1×).
- Updated the executable benchmark to use CUDA events over repeated batches of operations, with warm-up and five timing samples. It now also reports CUDA compute capability, VRAM size, and the TF32 matmul setting.
- This second run checks that the result is not an artifact of Python wall-clock timing and synchronization overhead. It remains a synthetic GEMM benchmark, not a complete Krea generation benchmark.
- Pending: rerun `debug.py` from PyCharm and compare the updated measurements.


## Transformer compute dtype findings — GTX 1650

- The synthetic projection benchmark was run twice with CUDA-event timing. FP32 won all 6 cases on the GTX 1650 (compute capability 7.5); FP16 was approximately 5.8–7.7 times slower in the CUDA-event run. TF32 matmul was disabled.
- This is evidence for using FP32 as the initial activation/compute baseline on this GPU. It does not prove end-to-end Krea generation speed, and it does not change the GGUF's native Q4_K/Q5_K storage.
- The next executable diagnostic in `debug.py` dequantizes one actual Q5_K attention projection and one actual Q4_K block projection, one at a time, then benchmarks FP32 and FP16 CUDA linear operations at 64 and 256 tokens. It reports dequantization time, host-memory delta, transfer time, GPU peak allocation, timing, and output error.
- Run `debug.py` with no arguments in PyCharm for this real-tensor test. Use `--dtype-only` to repeat the synthetic test, `--gguf-only` for metadata inventory, or `--image path\to\image.png` for the VAE round-trip.
- The real-tensor test is a projection microbenchmark, not a full transformer forward pass. It does not write intermediate tensors or load the full model.


## Next test — tiled quantized-weight execution

- Added a real-tensor comparison of full FP32 dequantization against row-tiled dequantization followed immediately by FP32 linear operations.
- Tests one Q5_K attention output projection and one Q4_K block projection, with tile sizes 64, 128, 256, and 512 rows.
- Checks numerical equivalence against the full-dequantization reference and reports total time, dequantization/transfer/GEMM time, GPU peak allocation, and host RAM delta.
- No full model load and no intermediate files. Run `debug.py` with no arguments; `--gguf-tensor-bench` retains the previous one-tensor-at-a-time dtype benchmark.
- This is an execution-path prototype benchmark, not yet the production transformer loader/kernel.


## Next test — parallel tiled GGUF dequantization

- The real Q4_K/Q5_K tiled benchmark passed numerically and reduced GPU peak allocation substantially, but CPU dequantization remained the dominant cost.
- Added a bounded ThreadPoolExecutor benchmark for 1, 2, 4, and 8 CPU workers, using 256-row tiles from the same real projections. Only one batch of tiles (at most the worker count) is in flight; each tile is checked against a full dequantized reference before release.
- This isolates whether NumPy/GGUF dequantization benefits from CPU thread-level parallelism without changing the model execution path. It is a benchmark only, not a production optimization.
- Run `debug.py` with no arguments in PyCharm for this test. Use `--tiled-bench` to repeat the prior GPU tile comparison. No intermediate files are written.


## Parallel dequantization benchmark results — GTX 1650

- User-run test passed for both real projections with exact tile/reference equality (`max_err=0`).
- Q5_K best observed setting: 4 workers at 282.2 ms; Q4_K best: 2 workers at 236.5 ms. Eight workers regressed for both, so higher concurrency is not assumed to help.
- Updated the executable diagnostic to tune 1/2/4 workers against 128/256/512-row tiles, with three repeats and median timing. It reports the best configuration per tensor while validating every tile against the full reference.
- Run `debug.py` with no arguments in PyCharm. No files are written.


## Tiled dequant tuning results — GTX 1650

- Three-repeat tuning passed all 18 Q4_K/Q5_K configurations with exact equality against the full dequantized reference.
- Best Q5_K result: 128-row tiles, 2 workers, 265.6 ms median.
- Best Q4_K result: 256-row tiles, 2 workers, 229.4 ms median.
- Four workers and 512-row tiles did not improve the best timings. The next diagnostic measures complete-block FP32 dequantization and retained CPU RAM for two representative blocks, which informs block-swapped weight reuse across denoising steps.


## Qwen3-VL text encoder integration — 2026-12-12

- User supplied the working low-level llama.cpp encoder pattern previously
  used with UMT5 GGUF: load model/vocab/context through the C API, tokenize,
  create a batch, evaluate, and copy per-token output pointers into NumPy.
- For Qwen3-VL, the executable diagnostic uses `llama_decode()` (not
  UMT5's `llama_encode()`). Configured GGUF:
  `C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\text_encoders\\Qwen3VL-4B-Instruct-Q4_K_M.gguf`.
- User ran `debug_text_encoder.py`: 13 tokens, embedding width 2560,
  shape (13,2560), all finite, elapsed 3.0 s. Result:
  `PASS_FINAL_TOKEN_EMBEDDINGS`. This confirms final per-token embeddings
  and the expected Krea text width; it does not confirm intermediate taps.
- Binding API discovery returned candidates including
  `llama_get_layer_output`, `llama_get_embeddings`,
  `llama_get_embeddings_ith`, and `llama_get_embeddings_seq`.
- Updated `debug_text_encoder.py` to probe the custom
  `llama_get_layer_output(ctx, &token_count, &embedding_width)` ABI seen
  in the user's earlier custom llama.cpp integration. It checks returned
  shape/finiteness and compares against the final per-token embeddings.
  This ABI has no layer-index argument, so a successful call alone cannot
  establish access to 12 distinct hidden-state layers.
- Latest diagnostic update commit: `0cdf23fca445c7c06f46be4b117df76a8e1c1dad`.
- Pending user-run test: report `[LAYER_OUTPUT]`, `[RESULT]`, and any
  `[FAIL]`. If the custom function only returns the final layer, next
  investigate the installed llama.cpp source/build or add an explicit
  per-layer capture callback/API. Do not claim 12 taps are available until
  twelve distinct [tokens,2560] outputs are verified.
- Keep the proven final-embedding path intact. No encoder tensors or
  intermediate outputs are written to disk.


### Qwen3-VL layer-output probe — user result — 2026-12-12

- User-run `llama_get_layer_output(ctx, &token_count, &embedding_width)`
  returned a valid finite array of shape (13,2560), matching token count and
  width. Its maximum absolute difference from the per-token
  `llama_get_embeddings_ith` output was 4722.42, so it is a distinct buffer.
- The function interface tested has no layer-index argument. This confirms
  one distinct layer-output buffer, not twelve separately addressable taps.
  The 12-tap requirement remains unresolved; do not treat the API candidate
  count as a count of available hidden-state layers.
- User requested native llama.cpp verbosity be disabled for future tests.
  Updated `debug_text_encoder.py` to install a no-op native
  `llama_log_set` callback before model loading and to print a compact
  `[LOG]` status. It also reports the exposed layer-output signature,
  argtypes, and first docstring line where available.
- Latest diagnostic commit: `e8bd9725fc6958f10b49c33a786c623e11ddc8a3`.
- Pending: user-run diagnostic to verify native log suppression and return
  the compact `[LAYER_API]`, `[LAYER_OUTPUT]`, and `[RESULT]` lines.
  Next implementation decision depends on the actual callable ABI and the
  installed llama.cpp build; likely need a per-layer capture extension if
  the custom function exposes only a single final buffer.


### Native llama.cpp logging and captured layer identification — 2026-12-12

- User-run verification confirms `llama_log_set` callback installation:
  `[LOG] llama_cpp_verbose=off native_callback=installed`. Native llama.cpp
  console output is now suppressed by the diagnostic's no-op callback.
- The exposed function reports:
  `Get captured Qwen3-VL block-24 hidden states.`
  Its ABI accepts only context, token-count pointer, and embedding-width
  pointer; there is no layer selector. Therefore the buffer is specifically
  the captured block-24 output, not an arbitrary layer and not twelve taps.
- The distinct buffer remains finite with shape (13,2560); max difference
  versus `llama_get_embeddings_ith` is 4722.42.
- Conclusion: the current custom llama.cpp build captures one designated
  hidden layer (block 24). Krea conditioning requires twelve hidden-state
  taps, so a multi-layer capture facility must be added to the native
  llama.cpp backend/binding. Do not infer or fabricate the other eleven
  layers from this one output.
- User-run diagnostic: `PASS_FINAL_TOKEN_EMBEDDINGS`; layer output probe
  available and distinct. No twelve-layer capture test has passed yet.


### MiniMax-H3 repository reference checked — 2026-12-12

- Checked `ziyaad30/my-h3-tests`, especially
  `ComfyUI-H3/h3_text_encoder.py` and its low-level extraction call.
  This is the authoritative Python-side reference for the custom
  `llama_get_layer_output(ctx, token_count*, embedding_width*)` ABI and
  copying the returned FP32 token matrix.
- The H3 call site confirms the API was deliberately used for Qwen hidden
  features in the H3 conditioning pipeline. The current native function
  docstring identifies its captured tensor as Qwen3-VL block-24 output.
- The inspected H3 repository provides the Python integration/call-site
  reference; it does not expose the native C/C++ implementation of the
  modified llama.cpp function in the inspected tracked source. The native
  extension/build source still needs to be located before implementing
  multi-layer capture. Reuse the H3 API and integration as reference; do not
  change the working H3 project.


### Native capture implementation preparation — 2026-12-12

- User asked to implement multi-layer Qwen3-VL hidden-state capture for Krea 2.
- The H3 repository contains the Python-side call site but not the modified
  llama.cpp native source in the tracked files inspected so far.
- Added a compact `[NATIVE]` diagnostic to `debug_text_encoder.py` to print
  the installed Python binding path and native library path, where exposed.
  This identifies the exact binary/build to trace back to its source before
  changing the native capture implementation.
- Commit: `676d3b1079dc693cb95ba2c922ad4272ff7acd12`.
- Next: user runs the diagnostic and supplies only the `[NATIVE]` line.
  Then locate matching native source/build and implement selectable capture
  for the 12 required Qwen3-VL layers, preserving the existing block-24 API
  for H3 compatibility. Native log suppression remains enabled.


### Installed native llama.dll identified — 2026-12-12

- User confirmed the active native binary is
  `C:\Users\User\anaconda3\envs\Minimax-H3-Modal\Lib\site-packages\llama_cpp\lib\llama.dll`.
  Python binding is the matching `llama_cpp\llama_cpp.py` in that environment.
- Native API docstring identifies the existing capture as block-24 output.
  The H3 GitHub repository contains the Python call site but not the native
  DLL source/build project. Do not patch or replace the DLL blindly; preserve
  H3 compatibility.
- Added compact build fingerprinting to `debug_text_encoder.py`: package
  version, DLL size and SHA-256, llama.cpp system info, and any recorded
  direct-install source URL/commit from package metadata.
- Commit: `7d2e9b83339407911758ed141ff5ed42fb8e7a25`.
- Next: obtain this fingerprint to identify the exact custom native build
  and source lineage, then implement the multi-layer capture API against
  matching native source. The existing H3 block-24 function must remain
  unchanged and callable.

### Original custom llama.cpp wheel source traced — 2026-12-12

- The active environment reports package version llama-cpp-python 0.3.17,
  DLL size 2,693,120 bytes, SHA-256
  fedbddffffee701480f425beec5bdb700bb8f4575e7bb5e1d8b6efeb282aebd7,
  CUDA architecture 750, and build source
  file:///C:/Users/User/PycharmProjects/My%20WHL/llama_cpp_python-0.3.17-cp312-cp312-win_amd64.whl.
- Located the matching public source/build repository:
  ziyaad30/custom_llama_cpp_python. It contains the exact wheel filename
  under build_layer24_wheel/ and build_layer24_cuda.bat.
- The build script identifies the original source checkout as
  C:\Users\User\PycharmProjects\TTS_Final\llama-cpp-python-layer-test.
  Its vendor/llama.cpp submodule is pinned in the repository to
  49bfddeca18e62fa3d39114a23e9fcbdf8a22388.
- The committed Python backup contains the binding-side API, but the
  committed tree does not contain the native llama_get_layer_output
  implementation. The native patch may exist as a local modification in the
  original checkout; this must be checked before replacing or rebuilding the DLL.
- Extended debug_text_encoder.py to inspect that exact checkout on the
  next PyCharm run. It reports the checkout HEAD, dirty status, submodule
  revision, and compact source-hit locations for the native function.
- This is source provenance discovery only. No native source has been
  modified and the installed DLL remains untouched. Preserve the existing
  block-24 API for H3 while adding multi-layer capture for Krea.
- Diagnostic update commit: 466ca2d88cfa31b1ae705d0509fa7a0ada257bd0.
- Next: run debug_text_encoder.py and return only
  [SOURCE_CHECKOUT] and [SOURCE_HITS]. If the original local checkout
  contains the patch, extend that exact native source. If not, recover the
  patch from local build artifacts/history before rebuilding.


### Real Krea Qwen3-VL conditioning confirmed — 2026-12-12

- User-run test with the actual Krea chat template passed. Tokenization used
  `add_special=False, parse_special=True`.
- Full prompt: 52 tokens. The system plus user-header prefix measured 34
  tokens and matched the beginning of the full token sequence exactly.
- Native callback captured all 12 required hidden-state tensors:
  `found=12/12`, no missing layers, shape and finiteness checks passed.
- Stacked tensor: `(52, 12, 2560)`. After removing the verified 34-token
  prefix, real prompt conditioning is `(18, 12, 2560)`, finite.
- Result: `PASS_KREA_LAYER_CALLBACK` and
  `PASS_KREA_PROMPT_CONDITIONING`. This is the first confirmed real
  Qwen3-VL multi-layer Krea conditioning input; it is no longer synthetic.
- Added `debug_conditioning_weights.py`, a metadata-only GGUF audit to
  identify the exact learned fusion/refiner/caption tensor names and shapes.
  It does not dequantize weights or write files.
- Next implementation step: map those actual checkpoint tensors into the
  fusion, refiner, and caption projector, then run the complete conditioning
  path using the captured real `(18,12,2560)` input. Do not substitute
  random/synthetic weights for the learned checkpoint parameters.


## Real Qwen3-VL conditioning connected to learned Krea text path — 2026-12-12

- User-run Krea chat-template diagnostic passed: 52 full tokens, measured 34-token system/user-header prefix, exact prefix token alignment, and 12/12 native Qwen3-VL layer captures.
- The resulting prompt conditioning is real user-prompt content with shape [18,12,2560], finite, after removing the verified 34-token prefix.
- User-run GGUF text-weight audit passed. It identified the learned layerwise fusion, 12:1 projector, refiner, and caption MLP weights in the actual Krea Q4_K_M GGUF.
- Updated the existing shared-projection execution path to accept a real [sequence,12,2560] tensor instead of only synthetic taps. The text encoder now passes its in-memory captured tensor directly into that path; no intermediate tensor files are written.
- The run still validates all shared projection matrices and executes both learned layerwise blocks, the learned projector, both refiner blocks, and txtmlp. It prints whether the conditioning input is real or synthetic.
- Pending user-run validation: the complete real-Qwen-to-Krea-conditioning chain. This is not yet an end-to-end image generation test.


## Real Qwen conditioning connected to the Krea DiT — 2026-12-12

- The shared-projection diagnostic now returns the actual learned caption
  conditioning tensor `[1, text_tokens, 6144]` in RAM after checking all 42
  shared projections, two layerwise fusion blocks, two refiner blocks, and
  caption projection.
- After Qwen encoding, `debug_text_encoder.py` explicitly frees the
  llama.cpp context and model and runs garbage collection before importing
  the Krea diagnostic. It then passes the real caption tensor into the
  28-block Krea DiT stack.
- The DiT diagnostic now accepts variable real text-token counts and builds
  the combined text/image sequence with the correct text boundary for image
  RoPE positions and final image-token extraction.
- This milestone uses eight synthetic latent patch vectors around the real
  Qwen-derived text sequence. It validates real text-to-DiT integration and
  all 28 real GGUF blocks, but is not yet full image generation or a real
  VAE-encoded image test. No intermediate tensors are written to disk.


## Krea debug entrypoint and isolated Qwen worker — 2026-12-12

- `krea_debug.py` is the single PyCharm launcher for the integrated text-to-DiT diagnostic.
- Qwen encoding lives in importable `krea_text_encoder.py`; its encoder runs in a spawned child process.
- The child sends only the real Qwen layer-tap array back to the parent and exits. Process termination unloads llama.cpp Python/native modules and releases its CUDA/RAM allocations before Krea weights are loaded.
- The parent then runs learned shared text conditioning and all 28 Krea DiT blocks.
- `debug_text_encoder.py` is retired as an entrypoint; use `krea_debug.py`.


## Real VAE latent patches connected to Krea DiT — 2026-12-12

- The integrated `krea_debug.py` path now selects a real image, runs the standalone Qwen-Image VAE encoder, applies the configured transformer latent normalization, and releases the VAE/CUDA allocations before loading DiT blocks.
- VAE image padding is configurable; the integrated path pads to a multiple of 16 so the 8x VAE latent grid is divisible by the Krea 2x2 patch size.
- `benchmark_dit_stack` accepts normalized real latents shaped `[1,16,1,H,W]`, patchifies them in channel/2x2 spatial order, and derives the image RoPE grid from the actual latent dimensions.
- A patchify/unpatchify exact round-trip check validates input ordering. The 28-block output is also unpatchified to a predicted latent tensor and checked for finite values.
- The existing synthetic 2x4 patch diagnostic remains available when no latent array is passed.
- The Qwen encoder still runs in its isolated spawned process; Torch/Krea diagnostics are imported only after that worker exits.
- Remote source wiring and static content checks completed. **The new real-image VAE-to-DiT path has not yet been run on the user's Windows/PyCharm environment.**
- Next user run: pull main and run `krea_debug.py`; choose a moderate image (e.g. 448x256 or 512x320) when prompted. Report only `[FAIL]`, `[VAE]`, `[DIT_INPUT]`, and final `[RESULT]` lines if anything fails.


## Correction: Krea is text-to-image — 2026-12-12

- The previous real-image VAE encoder path was incorrect for the intended Krea 2 Turbo workflow and is not the launcher workflow.
- `krea_debug.py` now starts from deterministic Gaussian latent noise for a 256x256 T2I diagnostic. It does not open or encode an input image.
- Real Qwen prompt conditioning is passed alongside the noise latent to the real 28-block DiT. The latent is patchified and the DiT output is unpatchified and checked for finite values.
- This remains a single diagnostic forward pass, not a completed diffusion sampler or generated image. Next implementation work is the correct Krea sampling/scheduler update across the configurable 4–8-step range, followed by latent denormalization and VAE decode.
- Remote source was updated and fetched back for verification; Windows/PyCharm runtime validation is pending.


## Full T2I DiT diagnostic passed — 2026-12-12

- User ran the real Qwen3-VL conditioning plus Gaussian T2I noise through
  the complete 28-block Krea DiT at a 256x256 output size.
- Result: `PASS_FULL_DIT_STACK`; blocks=28/28; image_kind=t2i_noise;
  patch_input=[1,256,64]; image_tokens=[1,256,6144];
  patch_output=[1,256,64]; predicted_latents=[1,16,1,32,32].
- Runtime: load 104.6 s, forward 9.0 s, elapsed 115.8 s.
  Peak CUDA VRAM 1785 MiB; peak process RAM 2847 MiB; finite=True;
  failures=0.
- This is a single model forward at a diagnostic timestep, not a sampled
  image. It confirms the 256-token image grid and full DiT forward pass.

## Turbo sampler reference and implementation

- Inspected the Krea 2 Diffusers pipeline and FlowMatchEulerDiscreteScheduler.
- Distilled/Turbo reference: custom raw sigmas are
  linspace(1.0, 1/steps, steps); fixed mu=1.15; exponential shift
  sigma' = exp(mu) / (exp(mu) + (1/sigma - 1)); append terminal sigma 0.
- Model timestep is sigma' * 1000; the pipeline passes timestep / 1000
  to the transformer, so the transformer receives sigma'.
- Deterministic scheduler update is
  sample_next = sample + (sigma_next - sigma_current) * predicted_velocity,
  with the sample upcast to FP32 for the update.
- Turbo uses guidance_scale=0.0 (CFG disabled). The reference recommends
  8 steps; implementation must keep the step count configurable and reject
  zero/non-positive values, with no arbitrary maximum.
- Added engine/krea2_scheduler.py with this schedule and Euler update,
  without adding a Diffusers runtime dependency.
- The scheduler module has not yet been runtime-tested on the user's machine.
  It is not yet wired into the 28-block DiT forward loop or VAE decode.
- Next: refactor the DiT diagnostic forward into a reusable per-timestep
  prediction function, integrate this scheduler across all steps, reverse
  latent normalization, decode with the already-validated FP32 Qwen VAE,
  and save the final PNG. Do not claim image generation until that full
  path has been run successfully.

## Maximum supported T2I resolution — required milestone

- Determine the largest reliable text-to-image output dimensions supported by the user's actual system: GTX 1650 4 GB VRAM, 16 GB system RAM, and the current Windows/PyTorch environment.
- Do not infer the maximum from the 256x256 diagnostic or estimate it from parameter counts. Measure it with the complete sampler plus VAE decode, including peak VRAM/RAM and whether Windows remains responsive.
- Increase resolution progressively using valid model dimensions, recording the largest successful size and the first failing size. Keep the test configurable and avoid writing intermediate latents or debug tensors to disk; only the final test image may be saved.
- This benchmark is part of completion, not an optional later optimization.



## First complete Krea Turbo T2I generation path wired — 2026-12-12

- `krea_debug.py` is now the text-to-image generation launcher: it asks for a prompt, step count (default 8), width and height (default 256x256).
- The isolated Qwen worker receives the user's prompt. Parent Torch/CUDA imports occur only after the worker exits and llama.cpp is unloaded.
- The launcher initializes Gaussian noise, builds the Krea Turbo FlowMatch Euler schedule (mu=1.15), passes the per-step shifted timestep into the actual 28-block DiT, and applies the Euler velocity update on every step.
- The DiT forward now returns its predicted latent velocity to the sampler. The completed latent is denormalized with the Qwen-Image VAE latent mean/std, decoded with the validated FP32 VAE, and saved as a PNG under `outputs/`.
- CFG remains disabled (guidance 0.0). Step count is configurable and must be positive. Width and height must be positive multiples of 16.
- No image-to-image path or input image picker is included. No intermediate latent/tensor files are written.
- **Runtime validation is pending.** Static source verification confirms the prompt handoff, per-step timestep input, scheduler update, latent return, and VAE decode are wired; it does not prove a generated image yet.
- First user run: pull latest `main`, open `krea_debug.py` in PyCharm, press Run, enter a prompt, accept defaults (8 steps, 256x256). Return only the final `[RESULT]` line or the `[FAIL]` line.
- Maximum-resolution testing remains mandatory after the first successful image: progressively test larger dimensions on the actual GTX 1650 4GB / 16GB RAM system and record the largest reliable size plus first failing size, peak VRAM/RAM and runtime.


## Flask Studio UI — 2026-12-12

- The project entry point is now root `app.py`: run it directly with the PyCharm Run button; Flask serves the interface at `http://127.0.0.1:7860`. No CLI prompts or command-line arguments are used.
- Added a custom dark, asymmetrical Studio interface (not the default centered blue Flask styling): left navigation rail, prompt editor, composition presets/custom dimensions, configurable inference steps, canvas preview, live activity/progress, elapsed time, and error reporting.
- Generation runs on a background thread; Flask remains responsive and exposes `/api/generate` and `/api/status`.
- `krea_debug.py` now exposes `generate_image(prompt, steps, width, height, progress)` for the web app. Existing T2I sampling, isolated Qwen worker exit before Torch import, scheduler, and FP32 VAE decode are preserved. I2I code was not changed.
- Added Flask to requirements and updated README launch instructions. Generated PNGs are saved under `outputs/`; no intermediate latents are written.
- Source-level changes pushed and fetched back for verification. Windows/PyCharm runtime and an actual generation through the browser remain untested pending the user's run.


## Live ETA display — 2026-12-12

- Live Activity displays elapsed time and a remaining-time estimate side by side.
- ETA uses measured sampler-step durations (rolling average of the latest three completed steps), plus a small final VAE allowance. It displays “Estimating…” until the first sampling step completes and updates after each subsequent step.
- The progress bar and step count continue to reflect completed DiT sampling steps. ETA is approximate; initial Qwen/model setup is not included in its per-step rate.
- Runtime validation remains pending on the user’s machine.


## User-configurable DiT memory trimming — 2026-12-12

- Exposed Trim Block Interval in the Studio render controls, defaulting to 7 transformer blocks.
- The selected positive integer is passed from the Flask request through `generate_image` to `benchmark_dit_stack`; Windows `EmptyWorkingSet` is invoked after each configured interval and at the end of the 28-block stack.
- Lower values (for example 1, 2, or 3) trim the Windows process working set more frequently. The setting has no arbitrary upper limit; values above 28 effectively trim at the end of the stack only.
- This controls Windows resident working-set trimming, not CUDA tensor allocation. It may reduce reported/system RAM residency but does not guarantee lower VRAM use or lower total memory demand.
- Runtime memory impact still needs to be measured by the user on the GTX 1650 system.


## Studio cancellation, block-level Denoising, and browser persistence

- Added a visible Cancel control while a generation is active. The request sets a cooperative cancellation event; the sampler checks it at every DiT block boundary, not only between complete sampling steps. A currently executing CUDA block must finish, then its temporary block tensors are released before cancellation exits. Cancellation is reported as CANCELLED, not as a generation error.
- Cancellation is also checked before text encoding, after the isolated Qwen worker returns, after conditioning, between denoising steps, and before VAE decode. An already-running text-encoder operation or VAE decode is not forcibly interrupted mid-operation.
- The Live Activity progress label is **DENOISING**. Progress is counted per completed transformer block across the entire render: total work is inference_steps × 28. The UI reports completed/total blocks, percentage, current step and block. ETA is recalculated from recent measured block durations, so it moves as blocks complete rather than waiting for a whole step.
- Browser localStorage persists the actual Studio input fields (prompt, width, height, inference steps, and trim-block interval) and restores them when the page is reopened. The current interface has no negative-prompt or precision selector to persist. The seed field is persisted separately.
- Source changes are pushed. Runtime cancellation, progress cadence, ETA accuracy, and browser persistence still require testing on the user's Windows/PyCharm machine.
- The mandatory maximum-resolution sweep remains outstanding: progressively test complete T2I generations and record peak VRAM, peak system RAM, runtime, largest reliable dimensions, and first failing dimensions on the GTX 1650 4 GB / 16 GB RAM system.

- Seed control: -1 selects a newly generated random 32-bit seed for each generation; any integer from 0 upward is used exactly for reproducible generation. Values below -1 are rejected by the API and constrained in the UI. Seed is saved/restored through browser localStorage.


## Optional Mystic Krea 2 LoRA integration — 2026-12-12

- The Mystic checkpoint was audited against the local Krea 2 Turbo GGUF:
  512 BF16 tensors, 256 complete A/B pairs, all 28 blocks, eight projection
  types per block, 256/256 exact target mappings, and no shape mismatches.
  A representative real `attn.wk` projection accepted the finite LoRA
  delta with matching [1536, 6144] dimensions.
- The checkpoint is configured at
  `C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\loras\\Mystic.safetensors`
  with hardcoded strength 1.0 in `management/settings.py`.
- Studio has an unchecked Mystic LoRA checkbox. Its state is persisted in
  browser localStorage and sent with the generation request.
- When unchecked, the checkpoint is not opened or loaded. When enabled,
  the 218 MiB BF16 checkpoint is loaded into CPU RAM once per generation;
  each block's eight A/B pairs are moved to CUDA with that block and applied
  as low-rank projection updates. Adapter tensors are released with the
  block, preserving sequential block residency. The CPU checkpoint state
  is released after denoising and before VAE decode.
- The existing base FP32 GGUF path and the disabled-LoRA path remain
  unchanged. The prior full Krea diagnostic implementation was restored
  in `debug.py`; the standalone architecture audit is now
  `debug_lora.py`.
- **Pending user runtime test:** first run one small render with the checkbox
  off to confirm the unchanged baseline, then enable Mystic and run the same
  prompt/seed/steps/resolution. Compare image output and memory/runtime.
  The integration is source-checked only; no LoRA-enabled image has yet been
  generated on the GTX 1650.
- The mandatory progressive maximum-resolution T2I sweep remains outstanding.
