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

// Glm5GpuStub.cpp -- no-CUDA fallback for the GLM-5.3-Flash GPU backend.
//
// The real definitions live in cuda/glm5/Glm5Gpu.cu and replace this
// translation unit's when ENABLE_CUDA is on (CMake drops this file from the
// source list).  Every entry point refuses, so TINYCODER_GLM_CUDA=1 on a
// CPU-only build fails loudly in Glm5Engine::load instead of silently running
// the CPU path under a GPU flag.

#include "Glm5Gpu.hpp"

namespace tinycoder::glm5gpu {

    struct Engine::Impl {};

    bool available() {
        return false;
    }

    Engine::Engine() = default;
    Engine::~Engine() = default;

    bool Engine::load(GGUFLoader &, const ModelConfig &, std::string *error) {
        if (error) *error = "this build has no CUDA support";
        return false;
    }

    bool Engine::forward(const std::vector<int32_t> &, std::vector<float> *) {
        return false;
    }

    bool Engine::forward(const std::vector<int32_t> &, std::vector<float> *,
                         std::string *error) {
        if (error) *error = "this build has no CUDA support";
        return false;
    }

    void Engine::armAbortPredicate(std::function<bool()>) {}

    void Engine::reset() {}

    uint32_t Engine::vocabSize() const {
        return 0;
    }

    size_t Engine::weightBytes() const {
        return 0;
    }

    size_t Engine::stateBytes() const {
        return 0;
    }

    bool Engine::streamingExperts() const {
        return false;
    }

    size_t Engine::cacheBytes() const {
        return 0;
    }

    size_t Engine::bytesCopied() const {
        return 0;
    }

    uint64_t Engine::expertCopies() const {
        return 0;
    }

    double Engine::stageMillis() const {
        return 0.0;
    }

    double Engine::copyMillis() const {
        return 0.0;
    }

}// namespace tinycoder::glm5gpu
