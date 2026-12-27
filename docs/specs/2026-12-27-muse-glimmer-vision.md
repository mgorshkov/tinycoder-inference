# Muse-Glimmer-1.5-30B vision encoder (1.1.0)

Status: proposed; the approach A and the four human decisions are resolved;
awaiting approval. The builder check's factual corrections are incorporated.

## Intent and why

The Muse-Glimmer 1.1.0 scope adds image/video input to the text-only target.
The checkpoint already ships the assets: `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`
and, in the packed folder, a 50-layer vision tower (INT4-affine Q4_1-equivalent
and INT8-symmetric Q8_0-equivalent weights). The engine has no vision/mmproj
path today (`MuseLoader` ignores the vision tensors; `Model` is text-only).
The vision path must not regress the published text rows, the DFlash-2
correctness gates, or the two-card 1M/split budget.

## Goals

- Load the Muse mmproj (GGUF) and the packed folder's vision tensors; expose the
  vision tower and projector in the engine's own C++/CUDA.
- Image and video input: patch 14, temporal patch 2, merge size 2, 32x32
  position embeddings, max positions 1024, RoPE theta 10000, 3 window + 1 full
  attention layers, hidden 1536, FFN 8960, 16 heads (head 96), GELU projector
  hidden 4096 to the text hidden, image token 200092, video token 200091, plus
  the image/video start/end/newline tokens the mmproj/tokenizer carry.
- Place the vision tower on card 1 beside the DFlash-2 engine; keep the target
  split/1M and the DFlash target source/tap stage correct; the default 2048
  one-card text row is unchanged.
- Accuracy against the llama.cpp Muse vision path (the same mmproj) on the same
  image and video clips, the end-to-end answers on the reference questions, and
  the text-only/DFlash/1M gates.
- CLI and API: `--image` / `--video` input and a Model-level image/video forward
  that feeds the vision features into the text embedding at the image/video
  token positions.
- Follow the repo rules: no inference library, warning-free Release build,
  header gate, files <2000 lines, MIT headers, docs/gates/benchmarks green.

## Non-goals

- Audio, the vision tower's training, the vision performance row before the
  parity/gate passes, link llama.cpp's clip/mtmd, another text model.
- The 1.1.0 version bump is the final step after the vision project.
- A 1M + vision + DFlash combination that does not fit the two cards is not
  forced: the design records the measured budget and grants/falls back without
  a load failure.

## Constraints

- Two 22 GB RTX 2080 Ti cards (sm_75). Current budget: target ~20 GB (split
  26/26), 1M global K/V f16 ~13.7 GB, DFlash-2 ~3 GB on card 1. The vision
  tower adds one 1.66 GB mmproj copy (810 tensors: 200 Q4_1, 100 Q8_0, 507 F32,
  3 BF16; the packed shard 4 is the same tower in the packed encoding, ~1.655 GB;
  treat them as alternatives, not both) and image/video scratch on card 1.
- The vision config is 50 layers, hidden 1536, FFN 8960, 16 heads, patch 14,
  patch_temporal 2, merge_size 2, 32x32 pos, max_position 1024, RoPE 10000,
  layer_norm 1e-5, full attention at every 4th layer plus the last (37
  block-diagonal 32x32 window layers, 13 full), use_ij_pos_encoding,
  video_compression_ratio 4 (total spatial compression: 2x2 average pool before
  the 2x2 pixel-shuffle merge), exact erf GELU, adapter fc1 6144->4096, fc2
  4096->4096, vision_projection 4096->6656. The mmproj carries image_size 896,
  mean/std, spatial_merge_size 2, projection_dim 6656, hidden/FFN/head/block,
  eps, use_gelu, projector_type; it carries NO patch_temporal, layer_types,
  window, RoPE theta, max positions, video_compression_ratio, token ids or
  newline token. The packed config's out_hidden_size 6144 conflicts with the
  tensor shape 6656; use the tensors.
- The text target keeps its 2048 auto window and F16 K/V; the 1M opt-in and
  TINYCODER_GPUS rules from the 1M design remain.
- The mmproj/tokenizer/config metadata and the llama.cpp Muse reference are the
  source of truth for preprocessing and token layout; the builder-settled calls
  are: LANCZOS-stretch resize; exact erf GELU; 1-indexed 2D RoPE; 2-frame
  temporal patch; 2x2 pixel-shuffle merge; video 2x2 pre-pool plus merge; 2 fps /
  600-frame / 2-frame-group sampling with `Time: X.Xs` timestamps; max_image_tokens
  4096 pre-merge patches (64x64) -> 1024 output tokens; the 32x32 position table
  bilinearly resized to the actual patch grid; tower ln_pre -> 50 blocks ->
  ln_post.

## Approaches

- **A. GPU vision tower from scratch (selected).** New CUDA vision kernels and
  a Muse vision module; native mmproj quantization; card 1 beside DFlash;
  llama.cpp Muse as the reference. Most work, consistent with the engine and
  the two-card budget.
- **B. CPU vision tower first.** Smaller first step and a correctness
  reference, but slow for interactive image/video use; the user chose the GPU
  path.
- **C. Link llama.cpp clip/mtmd.** The reference implementation, rejected:
  this engine implements its own kernels and links no inference library.

## Design

- **Loader.** `MmprojLoader` reads the mmproj GGUF (the complete tower) or the
  packed folder's shard 4 (the same tower in the packed encoding), per target
  folder, never both; it keeps the native Q4_1/Q8_0 weights where the kernels
  support them and reports the tensor shapes/quant types. The `mmproj` metadata,
  the config, and the tokenizer supply the shapes, image size, mean/std,
  spatial merge, projection dim, and the image/video token layout.
- **Preprocessing.** Image -> resize (LANCZOS stretch to image_size 896) and
  normalize (the mmproj mean/std) -> 14x14 patches -> 2x2 pixel-shuffle merge ->
  the merged token grid; video -> 2 fps / 600-frame / 2-frame-group sampling,
  `Time: X.Xs` timestamps, 2x2 average pre-pool plus the 2x2 pixel-shuffle merge
  (total spatial compression 4). Layout: image `<|image_start|>` 200080 +
  `<|patch|>` 200092 x N + `<|image_end|>` 200081; video `<|vid_start|>` 200082
  + timestamp text + `<|vid_frame_separator|>` 200087 + `<|vid_end|>` 200083.
- **Vision tower.** Patch embedding, ln_pre, 50 pre-LN blocks (16 heads, head 96,
  full at every 4th layer plus the last, RoPE theta 10000, the 32x32 ij position
  table bilinearly resized, FFN 8960 with exact erf GELU), ln_post, the 2x2
  pixel-shuffle merge (4x1536 = 6144), adapter fc1 6144->4096 (GELU), fc2
  4096->4096 (GELU), vision_projection 4096->6656; the output rows replace the
  image/video token embeddings in the text forward.
- **Placement and budget.** The vision tower and projector live on card 1
  beside the DFlash; the target split stays 26/26. The design measures the
  mmproj residency and the image/video scratch and records the granted
  combination (2048/1M, with/without DFlash); any combination that does not
  fit falls back to a smaller context without failing the load.
- **API and CLI.** A Model-level image/video input that produces the text
  tokens and injects the vision features, the tokenizer's image/video
  placeholders, and `--image` (files, in-tree decoders) / `--video` (caller-supplied
  RGB frame arrays) on the CLI/server surface. Text-only calls are unchanged.
- **Kernels.** New CUDA kernels for the patch/conv, layer norms, QKV/FFN
  GEMMs, window/full attention, RoPE, merge and projector, with a CPU reference
  used only by the tests; sm_75-compatible; no inference library.

## Verification

- Vision features and end-to-end answers against the llama.cpp Muse vision
  path on the same images/videos; the image and video token layouts.
- Text-only regression: the Muse text gate on both folders, the 512/406
  answers (the 512 top-3 is the stable gate; the 4th/5th near-tie is
  documented), DFlash-2 at 2048 and the 1M split, the 1M grant/fallback.
- Clean warning-free Release build, header gate, full suite, the docs
  (README/MODELS/ENVIRONMENT/benchmark notes), and the 1.1.0 bump last.

## Builder-settled calls (for review)

Asset per target folder (mmproj or packed shard, never both); the preprocessing
chain above; the kernels/runtime layout; the reference clips/tolerances; the
memory measurements; the docs/version bump sequencing. The builder check found
no quant or basic-geometry error in the 50 layers / 1536 / 8960 / 16x96 / 200
Q4_1 / 100 Q8_0.

## Resolved decisions

1. **Media input:** encoded image files decoded by in-tree code (no
   third-party header, no ffmpeg): PNG (8-bit RGB/RGBA/gray/palette),
   baseline JPEG, and PPM/PGM; video is supplied by the caller as pre-decoded
   RGB frames; one request may carry multiple images.
2. **Vision residency:** lazy on the first media request. Text-only loads, the
   1M/DFlash budget and the published rows stay unchanged; the first media
   request pays the 1.66 GB card-1 load.
3. **Fallback priority:** when 1M + vision + DFlash does not fit, the granted
   context shrinks first (vision and DFlash stay); the smaller window is
   reported, matching the existing 1M fallback.
4. **Platform scope:** the two-card 22 GB 2080 Ti pair (vision on card 1 beside
   DFlash, 26/26 split), plus a best-effort single-card path when the vision
   fits the single card's budget; if it does not fit, the text-only/window
   fallback applies and is reported.

## What is left to the builder

After those four answers: implement the loader, kernels, preprocessing,
injection, CLI/API; add the llama.cpp reference tests for image and video;
measure the card-1 residency/scratch and record the granted combinations;
update the docs; bump to 1.1.0 after the vision gate/parity pass.
