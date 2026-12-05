#pragma once

#include <cstdint>

// GPU GEMV for the deepseek2 (GigaChat3.1 MLA + MoE) decode path.
//
// The engine's existing quantised GEMV launchers (launchQGemvQ81) already
// dispatch Q4_K / Q5_K / Q6_K / Q8_0 and the IQ types, but they expect the
// weights to be device-resident.  deepseek2 weights are Q6_K (all the big
// matrices) and Q8_0 (attn_k_b), so this module keeps a device copy of each
// matrix, keyed by its host pointer, and uploads it once.
//
// Every entry point returns false when there is no CUDA device or the type or
// shape is unsupported, so the caller can fall back to the CPU path and the
// result stays correct — just slower.
namespace tinycoder::deepseek2gpu {

    /// True when a CUDA device is present and the kernels are compiled in.
    bool available();

    /// y = W x, with W a GGUF-quantised matrix of `rows` x `cols` (ne0 = cols,
    /// the input dimension) at `hostWeights`, and `hostX` a float32 vector of
    /// `cols` elements.  `hostOut` receives `rows` floats.
    ///
    /// `hostWeights` is uploaded on first use and kept resident; it must stay
    /// alive at the same address for the lifetime of the process, which holds
    /// for GGUF weights held in the model.  Returns false when unsupported.
    bool gemv(uint32_t type, const void *hostWeights, uint32_t rows, uint32_t cols,
              const float *hostX, float *hostOut);

    /// Drop every resident copy (test teardown, model unload).
    void clear();

}// namespace tinycoder::deepseek2gpu
