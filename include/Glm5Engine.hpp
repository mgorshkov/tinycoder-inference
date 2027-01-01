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

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ModelConfig.hpp"

namespace tinycoder {

    class GGUFLoader;

    /// @brief Reusable CPU reference forward for GLM-5.3-Flash (`glm5-next`).
    ///
    /// Owns the per-layer KDA conv/recurrent state and MLA latent cache, and
    /// keeps non-owning pointers into the GGUF loader's mmap.  The caller must
    /// keep the loader alive for the engine's lifetime (Model holds it in
    /// weightLoader_).  See tools/glm5_forward_probe.cpp for the reference
    /// implementation this wraps.
    class Glm5Engine {
    public:
        Glm5Engine();
        ~Glm5Engine();
        Glm5Engine(const Glm5Engine &) = delete;
        Glm5Engine &operator=(const Glm5Engine &) = delete;

        /// @brief Build the weight/state map from a fully loaded GGUF.
        bool load(GGUFLoader &loader, const ModelConfig &config, std::string *error);

        /// @brief Feed tokens in order; writes the last token's logits.
        bool forward(const std::vector<int32_t> &tokens,
                     std::vector<float> *lastLogits);
        /// @brief Feed tokens in order and report why a failed forward failed.
        /// `*error` names the device/forward error or cancellation.  A
        /// cancelled forward clears the engine's partial state so the next
        /// session starts clean.
        bool forward(const std::vector<int32_t> &tokens,
                     std::vector<float> *lastLogits,
                     std::string *error);

        /// @brief Arm (or clear, with nullptr) the cooperative abort predicate.
        /// Polled between layers and attention/FFN blocks, including during
        /// batched prefill, so cancellation is observed before the first token.
        void armAbortPredicate(std::function<bool()> pred);

        /// @brief Clear conv/recurrent state and the MLA latent cache.
        void reset();

        uint32_t vocabSize() const;

        /// @brief True when this engine dispatches forward() to the CUDA
        ///        backend (TINYCODER_GLM_CUDA=1 at load time).
        bool usingCuda() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
        // Kept outside Impl so armAbortPredicate() also works before load().
        std::function<bool()> abortPredicate_;
    };

}// namespace tinycoder
