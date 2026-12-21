# Qwen4 Token Device-Resident Front Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the qwen4exp batch device-front chain to the single-token decode path so the residual, hc_mix output, hc_combine inject and block output stay on the device across layers, including the two-card and N-card layer-split peer boundaries.

**Architecture:** Extend the existing device front, GDN, router, MoE and shared-expert entry points with device-input/device-output variants. The token path initializes the N=1 front once per token, keeps the residual device-resident, runs attention/GDN/FFN mixing and combining on the device, and downloads the residual at the PLE layer and uses a device-to-device copy at peer boundaries when peer access is available. `Qwen4Peer` becomes a per-card worker pool; all multi-card runs default to the layer split (the two-card expert split is legacy), the two-card range keeps 22/18, and three or more cards distribute the trunk layers contiguously. Host-only fallbacks remain for unsupported shapes, an unready expert cache and `TINYCODER_QWEN4_TOKEN_FRONT_DEV=0`.

**Tech Stack:** C++20, CUDA 12.4 (sm_75), existing qwen35/qwen4 CUDA kernels, CMake targets `tinycoder_core`, `tiny_logits_probe`, `tinycoder_bench`.

**Spec:** `docs/superpowers/specs/2026-12-20-qwen4-llama-device-graph-design.md`

## Global Constraints

- Rebuild `tinycoder_core` explicitly, then the tools, in one command.
- A clean build must have zero warnings on every target.
- Every source file carries the canonical MIT header from `include/AlignedVector.hpp`.
- Comments are English.
- Every source file stays at or below 2,000 lines; split along section boundaries.
- Preserve the qwen4 text gate and `scripts/qwen4_two_card_parity.sh`.
- A benchmark row may not get slower; add no published row without a measured canonical-protocol result on the same box.
- Commit messages are one line, English, <=255 characters; do not push.

## Review Focus

- A failed device call after `hcMix` produced no host copy must fall back to the host path without reading stale host `mix`/`inject`.
- The peer thread(s) must use their own `GPUModel` and device front buffers; no pointer may cross from card 0 into a peer card's front.
- With more than two cards, every card boundary must carry the previous card's host residual into the next card; a peer that reuses card 0's device residual computes the wrong layers.
- Every multi-card run defaults to the layer split; the two-card expert split is the legacy path behind its env switch.
- Downstream host debug/route diagnostics must still receive the selected ids/weights when enabled.
- The device-only FFN path must refuse when the expert slices are not resident, instead of launching with uninitialized expert data.
- PLE and head host code must see a current residual after the device front has updated it.

---

### Task 1: Device token front primitives

**Files:**
- Create: `include/gpu/Qwen4MoeShape.hpp`
- Modify: `include/GPUCompute.hpp`
- Modify: `include/gpu/Qwen4Router.hpp`
- Modify: `include/gpu/Qwen4Shexp.hpp`
- Modify: `src/cpp/core/cuda/forward/GPUComputeQwen4Front.cu`
- Modify: `src/cpp/core/cuda/forward/GPUComputeQwen4Decode.cu`
- Modify: `src/cpp/core/cuda/forward/GPUComputeQwen4Router.cu`
- Modify: `src/cpp/core/cuda/forward/GPUComputeQwen4Shexp.cu`
- Modify: `src/cpp/core/cuda/forward/GPUComputeStream.cu`

**Interfaces:**
- Produces: `qwen4GdnBetaAlphaDev(uint32_t, uint32_t, std::string &)`;
  `qwen4GdnBetaDecayDev(uint32_t, uint32_t, const float *, const float *,
  const float *, const float *&, const float *&, std::string &)`;
  optional device beta/decay arguments on `qwen4GdnFrontDev`;
  `qwen4MoeDecodeDev(...)` and device-input/output kwargs on
  `qwen4MoeDecode`; optional device-id/weight outputs on `qwen4MoeRouter`;
  device-accumulation kwargs on `qwen4ShexpBatch`; optional device inputs on
  `qwen4ShexpDownDev`; `qwen4MoeDecodeDevReady(...)`.

- [ ] **Step 1: Add the new declarations and device members.**

  Add the signatures to the headers exactly as consumed by Task 2.  Add
  `q4GdnBetaAlphaDev_`, `q4GdnBetaDev_`, `q4GdnDecayDev_`, their capacities and
  `q4GdnNormW_`; free them in `GPUModel::clearGpuStreamCache`.

- [ ] **Step 2: Implement the GDN beta/decay device path.**

  Add a kernel that reads `betaAlpha[2*nVHeads]`, computes
  `beta = sigmoid(ba[hv])` and `logDecay = softplus(ba[nVHeads+hv] +
  dtBias[hv]) * ssmA[hv]`, and writes both device arrays.  Extend
  `qwen4GdnFrontDev` to accept device beta/logDecay pointers and to use a cached
  device copy of `hostNormW`; when both are supplied it performs no host copy of
  those small inputs.

- [ ] **Step 3: Implement device-input/output MoE and shared expert.**

  Extend `qwen4MoeDecode` with optional device x/output and device ids/weights.
  When device ids are supplied, require every expert slice in the stream cache
  to be valid before launching; otherwise return false so the caller uses the
  host-staged path.  Add `qwen4MoeDecodeDev` writing into `moeAccDev_`.  Extend
  `qwen4ShexpDownDev` with optional device x, device gate input and device
  accumulation, and extend `qwen4ShexpBatch` to run that accumulation without a
  host download.  Extend `qwen4MoeRouter` to return the device id/weight
  pointers while optionally still filling host diagnostics.

- [ ] **Step 4: Build the core target and fix every warning.**

  Run: `cmake --build build-release --target tinycoder_core -j 20`
  Expected: exit 0 and no compiler warnings.

- [ ] **Step 5: Commit.**

  ```bash
  git add include src/cpp/core
  git commit -m "qwen4: device-input token MoE, GDN beta and shared-expert primitives"
  ```

### Task 2: Token front wiring and peer handoff

**Files:**
- Create: `src/cpp/core/ModelForwardQwen4Moe.hpp`
- Create: `src/cpp/core/ModelForwardQwen4BatchSplit.hpp`
- Create: `src/cpp/core/ModelForwardQwen4TokenSplit.hpp`
- Create: `src/cpp/core/ModelForwardQwen4TokenGraph.hpp`
- Modify: `src/cpp/core/ModelForwardQwen4.cpp`
- Modify: `src/cpp/core/ModelForwardQwen4BatchLayers.hpp`
- Modify: `src/cpp/core/Qwen4Peer.hpp`
- Modify: `src/cpp/core/Qwen4Peer.cpp`
- Modify: `docs/superpowers/specs/2026-12-20-qwen4-llama-device-graph-design.md`

**Interfaces:**
- Consumes: all Task 1 entry points.
- Produces: token decode device front, gated by
  `TINYCODER_QWEN4_TOKEN_FRONT_DEV` (default on), with host fallback.

- [ ] **Step 1: Move the token MoE lambda to a section fragment.**

  Move `moeFfn` out of `ModelForwardQwen4.cpp` into
  `ModelForwardQwen4Moe.hpp`, included at the same point.  This is a movement
  of the existing lambda; add the canonical header and keep comments English.

- [ ] **Step 2: Wire the N=1 residual and mixers.**

  At token start initialize `qwen4FrontResInit`; run `hcMix` with host outputs
  only when a host consumer needs them.  Download/upload the residual around
  the PLE block, before the head, and at the two-card layer boundary.  Use
  `qwen4FrontCombine` with `qwen4FrontBlockDevPtr()` and
  `qwen4MoeAccDevPtr()` for the device branches.

- [ ] **Step 3: Wire device attention, GDN and FFN.**

  For a supported full-attention layer call `qwen4AttnFull` with the device mix
  and `bmmDevOut` `attnO` into the block buffer.  For the token GDN use
  `gemvDevice` for QKV and beta/alpha, the device beta/decay path,
  `qwen4GdnFrontDev`, `bmmDevOut` for `ssm_out`, and the device combine.  For a
  single-card or layer-split FFN use the device router, device MoE and
  `qwen4ShexpBatch` device accumulation; keep the host split path otherwise.
  A device hcMix/attention/GDN failure refuses the token rather than mixing
  a host path with a stale device inject; unsupported shapes and an unready
  expert cache choose the host path up front, and
  `TINYCODER_QWEN4_TOKEN_FRONT_DEV=0` restores the host front end to end.

- [ ] **Step 4: Handle the two-card and N-card peer.**

  `Qwen4Peer` starts one worker per peer card and exposes per-card `post`/`join`;
  `qwen4LayerRange` keeps the two-card 22/18 split and distributes the trunk
  layers contiguously for three or more cards.  At each boundary the previous
  card records an event; the next card allocates its front, waits on that
  event, and copies the residual with `cudaMemcpyPeerAsync`.  When peer access
  is unavailable the host-mirror handoff remains.  In expert-split mode the card-0
  front may serve attention/GDN, while the existing two-card MoE split stays
  host-staged and the combine still runs on the device with the host block.

- [ ] **Step 5: Build and run the available gates.**

  Run: `cmake --build build-release --target tinycoder_core tiny_logits_probe tinycoder_bench -j 20`
  Expected: exit 0, no warnings.  Run the qwen4 text gate and
  `scripts/qwen4_two_card_parity.sh` on the two cards; both must pass.

- [ ] **Step 6: Commit.**

  ```bash
  git add src/cpp/core docs/superpowers/specs/2026-12-20-qwen4-llama-device-graph-design.md
  git commit -m "qwen4: token decode keeps the front device-resident across layers"
  ```

### Task 3: Verification, fallback and record

**Files:**
- Modify: `docs/superpowers/specs/2026-12-20-qwen4-llama-device-graph-design.md`

- [ ] **Step 1: Run the correctness gates with the front on and off.**

  Run the qwen4 single-card and two-card text gates, the layer-split text gate
  (and an N-card layer-split arm when N > 2 devices are available),
  `scripts/qwen4_two_card_parity.sh`, and the CPU suite.  Confirm the
  `TINYCODER_QWEN4_TOKEN_FRONT_DEV=0` path still answers and matches the device
  path's tokens.

- [ ] **Step 2: Measure before trusting.**

  Run the canonical protocol three times serially, with the front off and on,
  on the same box.  Record the spread and compare against the published row.
  Do not update a benchmark row from an unmeasured or env-knob number.

- [ ] **Step 3: Record the result in the spec.**

  Add a round section with the measured numbers, the gate results and any
  falsified attempt.  Leave the CUDA-graph replay for the next task once this
  front is the default.

- [ ] **Step 4: Commit.**

  ```bash
  git add docs/superpowers/specs/2026-12-20-qwen4-llama-device-graph-design.md
  git commit -m "docs: token device front results and gate status"
  ```

### Task 4 (follow-up): Token CUDA-graph replay

Status: implemented in the same `qwen4-two-card` feature commit; the GPU gates
are still pending.  The graph covers a card's trunk layer range after PLE, not
the PLE block, card-to-card handoff, head or MTP capture.

**Files:**
- Create: `src/cpp/core/ModelForwardQwen4TokenGraph.hpp`
- Modify: `src/cpp/core/ModelForwardQwen4.cpp`
- Modify: `src/cpp/core/ModelForwardQwen4BatchLayers.hpp`
- Modify: `include/gpu/Qwen4Attn.hpp`
- Modify: `src/cpp/core/cuda/forward/GPUComputeQwen4Attn.cu`
- Modify: `include/gpu/Qwen4GdnState.hpp`
- Modify: `src/cpp/core/cuda/forward/GPUComputeQwen4GdnState.cu`
- Modify: `src/cpp/core/cuda/forward/GPUComputeQwen4Front.cu`
- Modify: `include/GPUCompute.hpp`
- Modify: `include/GPUComputeQwen4.hpp`

**Steps:**
- [x] Pass the attention position as a device scalar and expose a host K/V sync
  for graph replays.
- [x] Make the front device buffers grow-only and add a reallocation epoch.
- [x] Capture two GDN conv-parity graph variants and switch the cached parity
  after every replay; preserve current device GDN state across speculative
  batch `nTok`, while dropping the graph exec on every batch.
- [x] Wire per-card capture/replay into the token main/peer ranges with
  `TINYCODER_QWEN4_GRAPH` and eager/launch-failure fallbacks.
- [x] Add compile-time graph/GDN API contract tests and record the CPU results.
- [ ] Run the qwen4 text gate, `scripts/qwen4_two_card_parity.sh` with
  `TINYCODER_SPEC=0`, and the canonical benchmark on the two-card box; record
  the measured row.
