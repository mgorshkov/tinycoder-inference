# Muse-Glimmer-1.5-30B Vision Encoder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add image and video input to the Muse-Glimmer target by loading the Muse mmproj, running the 50-layer vision tower and projector on card 1, and injecting the image/video features into the text embeddings.

**Architecture:** New `MuseVision`/`MmprojLoader` units plus a CUDA vision engine behind the existing `Model` and CLI; the text-only path, the 26/26 target split, the 1M grant, and DFlash-2 stay as they are. The vision weights load lazily on first media; image files use `stb_image`, video frames are caller-supplied RGB; a 1M+vision+DFlash shortfall shrinks the granted context first.

**Tech Stack:** C++20, CUDA (sm_75), the engine's existing GGUF/quant/int8 GEMM infrastructure, GoogleTest, llama.cpp's Muse vision (`llama.cpp/tools/mtmd/models/muse-glimmer.cpp`) as the parity reference.

**Spec:** `docs/specs/2026-12-27-muse-glimmer-vision.md`

## Global Constraints

- No inference library is linked; vision kernels and the loader are from scratch in this tree.
- Warning-free Release build, `./scripts/check_headers.sh`, `git diff --check`, files under 2,000 lines, English comments, canonical MIT header on every new file.
- One-line commit messages <=255 characters; do not push.
- The default Muse text row, the both-folder text gate, the 512/406 answers, DFlash-2 at 2048 and 1M, and the 1M grant/fallback must not regress.
- Two 22 GB RTX 2080 Ti cards (sm_75); vision on card 1 beside DFlash; lazy load on first media; the four decisions in the spec.
- Image token layout 200080/200092/200081; video 200082 + timestamp + 200087 + 200083; no image-newline token.
- The 1.1.0 CMake version bump is the last task after the vision gate/parity pass.
- Do not benchmark on a debug build; one GPU job at a time.

## Review Focus

- Text-only calls with no media must be bit-identical to today, including with vision weights absent or the mmproj file missing (the engine reports the missing asset and stays text-only, never crashes).
- Odd image sizes/aspect ratios: the LANCZOS stretch to 896 and the 32x32 position table resize must handle a non-square image without out-of-range patches.
- Video frames with wrong count/grouping or timestamps: the 2 fps / 600-frame / 2-frame-group sampling must refuse or clamp predictably.
- Memory: the lazy 1.66 GB load must not change the 1M/DFlash budget before the first media request; a combination that does not fit shrinks the granted context first and reports it.
- Multiple images in one request and repeated media: the token layout and the lazy load/unload must be stable across calls.

---

### Task 1: mmproj metadata and loader

**Files:**
- Create: `include/MmprojLoader.hpp`, `src/cpp/core/MmprojLoader.cpp`
- Test: `unit_tests/MmprojTest.cpp`

**Interfaces:**
- Consumes: `GGUFLoader`/`QuantizedMatrix`, `ModelConfig`.
- Produces: `MuseVisionConfig` (50 layers, 1536/8960/16x96, patch 14, temporal 2, merge 2, pos 32x32, RoPE 10000, full at 3,7,...,49, image_size 896, mean/std, projection 6656, image/video token ids); `MmprojLoader::load(path, config, tensors, err)`; the HF packed vision-tensor table for the packed folder.

- [ ] **Step 1: Write failing tests** asserting the mmproj's layer/block counts, the 50/13 full/window split, the image_size 896, projection_dim 6656, the Q4_1/Q8_0 counts and the missing-vision error.
- [ ] **Step 2: Run** `./build-release/unit_tests/tinycoder_test --gtest_filter=MmprojTest.*`, expected FAIL.
- [ ] **Step 3: Implement** `MmprojLoader` reading the mmproj GGUF; validate every tensor shape and quant type; report errors without partial state.
- [ ] **Step 4: Run** the test, expected PASS.
- [ ] **Step 5: Commit** `feat: muse vision mmproj loader`.

### Task 2: packed-folder vision weights

**Files:**
- Modify: `include/MuseLoader.hpp`, `src/cpp/core/MuseLoader.cpp`
- Test: `unit_tests/MmprojTest.cpp`

**Interfaces:**
- Consumes: the Task 1 config/tensor table; `MuseLoader`'s safetensors reader.
- Produces: the packed folder's vision tensors (INT4-affine/Q4_1 and INT8-symmetric/Q8_0, row order) as a `QuantizedMatrix` source equivalent to the mmproj; a per-folder source selector that never loads both.

- [ ] **Step 1: Write failing tests** comparing the packed shard 4 tensor set/shapes/quant against the mmproj's and asserting the source selector rejects a mixed load.
- [ ] **Step 2: Run** the filter, expected FAIL.
- [ ] **Step 3: Implement** the packed vision load/conversion; keep the text loader's behavior.
- [ ] **Step 4: Run** the test, expected PASS.
- [ ] **Step 5: Commit** `feat: packed muse vision weights`.

### Task 3: image preprocessing and token layout

**Files:**
- Create: `include/MuseVisionImage.hpp`, `src/cpp/core/MuseVisionImage.cpp`
- Test: `unit_tests/MuseVisionImageTest.cpp`
- Decode in-tree (no third-party header): PNG, baseline JPEG, PPM/PGM

**Interfaces:**
- Consumes: the Task 1 config; `stb_image` (vendored header).
- Produces: `decodeImageFile(path, rgb, w, h, err)`; `preprocessMuseImage(rgb, w, h, cfg, patches, gridW, gridH, tokens, err)`; the layout 200080 + 200092*N + 200081.

- [ ] **Step 1: Write failing tests** for a tiny solid image, a non-square image, and the token count/ids; the 896 stretch and the 2x2 merge.
- [ ] **Step 2: Run**, expected FAIL.
- [ ] **Step 3: Implement** the decode/resize/normalize/patch/temporal/merge/token layout.
- [ ] **Step 4: Run**, expected PASS.
- [ ] **Step 5: Commit** `feat: muse vision image preprocessing`.

### Task 4: vision tower and projector kernels

**Files:**
- Create: `include/gpu/MuseVisionGpu.hpp`, `src/cpp/core/cuda/muse/MuseVisionGpu.cu`
- Test: `unit_tests/MuseVisionGpuTest.cpp`

**Interfaces:**
- Consumes: the Task 1/2 weights; the Task 3 patches; the sm_75 GEMM/int8 infrastructure.
- Produces: `buildVision`, `encodeImage` (patch embed -> ln_pre -> 50 blocks -> ln_post -> merge -> fc1/fc2 -> vision_projection), returning the 6656-wide rows per merged patch.

- [ ] **Step 1: Write failing tests** for the patch embed, ln_pre/post, one block's attention, the erf GELU, the pixel-shuffle merge, and the projector vs a small CPU reference; the full-tower test against the llama.cpp Muse features.
- [ ] **Step 2: Run**, expected FAIL.
- [ ] **Step 3: Implement** the kernels; keep the text Muse kernels untouched.
- [ ] **Step 4: Run**, expected PASS.
- [ ] **Step 5: Commit** `feat: muse vision tower kernels`.

### Task 5: video frames

**Files:**
- Modify: `include/MuseVisionImage.hpp`, `src/cpp/core/MuseVisionImage.cpp`
- Test: `unit_tests/MuseVisionImageTest.cpp`

**Interfaces:**
- Consumes: Task 1/3; caller-supplied RGB frame arrays.
- Produces: `preprocessMuseVideo(frames, count, w, h, cfg, tokens, err)` with 2 fps / 600-frame / 2-frame groups, `Time: X.Xs` text, the 2x2 average pre-pool, and the 200082/200087/200083 layout.

- [ ] **Step 1: Write failing tests** for frame grouping, the timestamps, the pre-pool/merge shape, and the token layout.
- [ ] **Step 2: Run**, expected FAIL.
- [ ] **Step 3: Implement** the video preprocessing.
- [ ] **Step 4: Run**, expected PASS.
- [ ] **Step 5: Commit** `feat: muse vision video preprocessing`.

### Task 6: text embedding injection, Model API and CLI

**Files:**
- Modify: `include/Model.hpp`, `src/cpp/core/ModelForward.cpp`, `src/cpp/core/ModelGeneration.cpp`, `src/cpp/core/Tokenzier.cpp`, `src/cpp/tools/tiny_runtime.cpp`
- Test: `unit_tests/ModelTest.cpp`

**Interfaces:**
- Consumes: Task 3/5 tokens; Task 4 features.
- Produces: `Model::forwardMedia(tokens, images, frames, computeAllLogits)` replacing the media token embeddings with the vision rows; `--image`/`--video`; the tokenizer's special tokens.

- [ ] **Step 1: Write failing tests** that an image+question reaches the vision path, a text-only call is unchanged, and the tokenizer emits the image/video special tokens.
- [ ] **Step 2: Run**, expected FAIL.
- [ ] **Step 3: Implement** the injection/API/CLI.
- [ ] **Step 4: Run**, expected PASS, and the existing text-only tests.
- [ ] **Step 5: Commit** `feat: muse vision input injection`.

### Task 7: lazy residency, placement and fallback

**Files:**
- Modify: `src/cpp/core/ModelForwardMuse.cpp`, `src/cpp/core/ModelLoad.cpp`, `include/Model.hpp`
- Test: `unit_tests/ModelTest.cpp`

**Interfaces:**
- Consumes: Task 4 build/encode; the 1M/DFlash budget.
- Produces: lazy card-1 vision load on first media; the context-first 1M+vision+DFlash fallback with the reported grant; the best-effort single-card path; text-only loads unchanged.

- [ ] **Step 1: Write failing tests** that a text-only load does not allocate the vision weights, the first media loads them, and the 1M+vision+DFlash budget shrinks the granted context with a reason.
- [ ] **Step 2: Run**, expected FAIL.
- [ ] **Step 3: Implement** the lazy load/fallback.
- [ ] **Step 4: Run**, expected PASS.
- [ ] **Step 5: Commit** `feat: muse vision lazy residency and fallback`.

### Task 8: llama.cpp reference, gates, docs and version

**Files:**
- Test: `unit_tests/MuseVisionRefTest.cpp`
- Modify: `README.md`, `MODELS.md`, `ENVIRONMENT.md`, `benchmarks/gpu/BENCHMARKS-2080TI.md`, `CMakeLists.txt`

**Interfaces:**
- Consumes: all prior tasks; the llama.cpp Muse tooling.

- [ ] **Step 1: Build/run** the llama.cpp Muse reference on the chosen image/video clips; record the feature tolerance and the answers.
- [ ] **Step 2: Add** the reference tests and the text-only/DFlash/1M/512/406 gates.
- [ ] **Step 3: Run** the clean warning-free Release build, full suite, both-folder text gate, the DFlash/1M tests, and the new reference tests.
- [ ] **Step 4: Update** the docs and bump `CMakeLists.txt` to 1.1.0.
- [ ] **Step 5: Commit** `muse vision: image/video input, llama.cpp parity, 1.1.0`.

## Self-Review

Spec coverage: loader (Tasks 1/2), preprocessing/video (3/5), tower/projector (4), injection/API (6), lazy/fallback/platform (7), reference/gates/docs/1.1.0 (8). Type consistency: `MuseVisionConfig`, `MmprojLoader`, `preprocessMuseImage/Video`, `buildVision/encodeImage`, `Model::forwardMedia` are used consistently. Review Focus items map to Tasks 3/5/6/7. The tasks are sequential because each later kernel/test consumes the previous interfaces; Native execution keeps one context across them.

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-12-27-muse-glimmer-vision.md`. Please review it. The task chain is interface-dependent (each task feeds the next), so I recommend Native execution (one implementer across the chain, one final reviewer). Does it capture what you want, and should I proceed with Native execution?
