/*
 ⚡ TinyCoder AI

 Copyright (c) 2026-2027 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in all
 copies or substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 SOFTWARE.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ModelConfig.hpp"

namespace tinycoder {

    class GGUFLoader;

    /// @brief CUDA backend for the GLM-5.3-Flash (`glm5-next`) text decoder.
    ///
    /// This is a per-token device transliteration of the verified CPU reference
    /// in src/cpp/core/ModelGlm5.cpp (and tools/glm5_forward_probe.cpp): same
    /// layer order, same mHC Sinkhorn, the same KDA delta-rule recurrence, the
    /// same k-pool sparse indexer and the same MoE grouping.
    ///
    /// Two weight modes.  The default is resident: everything the decode reads
    /// is uploaded once at load().  With TINYCODER_GLM_STREAM=1 the routed MoE
    /// expert matrices (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`) stay in
    /// the host GGUF mmap, quantised, and only the experts the router selects
    /// for the current token are staged into a device cache through a pinned
    /// host buffer.  TINYCODER_GLM_EXPERT_CACHE=<N> sets the per-layer cache
    /// capacity in expert slots (0 = no reuse, copy the whole top-k every
    /// token; the default is the top-k itself).  The resident path is the
    /// verified one and is unchanged when streaming is off.
    ///
    /// Supported weight storage: F32 natively; GGUF block types that the
    /// engine's existing device GEMV reads in place (Q4_K/Q5_K/Q6_K/Q8_0/Q2_K/
    /// Q3_K/IQ2_XS/IQ2_S/IQ3_S/IQ3_XXS) stay quantised.  Everything else is
    /// dequantised to F32 once at upload, which is correct but grows VRAM.
    /// The 101.8 GB UD-IQ2_XXS checkpoint does not fit one 11 GB card; its
    /// routed experts (IQ2_XXS gate/up, Q2_0 down) are exactly what the
    /// streamed path serves, but the full checkpoint has not been run on a GPU
    /// here and is not claimed to run.
    ///
    /// Every entry point refuses (returns false) when there is no CUDA device or
    /// the model is unsupported, so a caller can keep the CPU path.
    namespace glm5gpu {

        /// True when a CUDA device is present and the kernels are compiled in.
        bool available();

        class Engine {
        public:
            Engine();
            ~Engine();
            Engine(const Engine &) = delete;
            Engine &operator=(const Engine &) = delete;

            /// Build the device weight store + per-sequence state from a fully
            /// loaded GGUF.  The loader must outlive the engine.
            bool load(GGUFLoader &loader, const ModelConfig &config, std::string *error);

            /// Feed tokens in order; writes the last token's logits.
            bool forward(const std::vector<int32_t> &tokens,
                         std::vector<float> *lastLogits);
            /// Error-returning variant: `*error` names the device/forward
            /// error or cancellation.
            bool forward(const std::vector<int32_t> &tokens,
                         std::vector<float> *lastLogits,
                         std::string *error);

            /// Arm (or clear, with nullptr) the cooperative abort predicate.
            /// Polled between tokens, layers and attention/FFN blocks.
            void armAbortPredicate(std::function<bool()> pred);

            /// Clear the device conv/recurrent state, MLA latent cache and k-pool.
            void reset();

            uint32_t vocabSize() const;

            /// Device bytes held by the weight store and by state+scratch, for
            /// the load report.  Zero when load() has not run.
            size_t weightBytes() const;
            size_t stateBytes() const;

            /// Expert cache / streaming report.  cacheBytes() is the VRAM held
            /// by the per-layer routed-expert cache (zero when streaming is
            /// off); bytesCopied() and expertCopies() are cumulative since
            /// load(), so a caller can derive bytes/token between two reads.
            bool streamingExperts() const;
            size_t cacheBytes() const;
            size_t bytesCopied() const;
            uint64_t expertCopies() const;

            /// Cumulative wall time spent copying expert bytes into the pinned
            /// host staging buffer (stageMillis) and DMA'ing them into the
            /// device cache (copyMillis, measured between GPU events on the
            /// default stream).  Zero when streaming is off.
            double stageMillis() const;
            double copyMillis() const;

        private:
            struct Impl;
            std::unique_ptr<Impl> impl_;
        };

    }// namespace glm5gpu

}// namespace tinycoder
