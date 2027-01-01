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

#include "Model.hpp"

#ifdef USE_CUDA

#include "gpu/DoryGpu.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {
    bool residentEnabled() {
        // The global CPU switch must disable every device path, including this
        // one; TINYCODER_DORY_GPU=0 is the architecture-specific switch.
        const char *g = std::getenv("TINYCODER_GPU");
        if (g != nullptr && g[0] == '0') return false;
        const char *e = std::getenv("TINYCODER_DORY_GPU");
        if (e != nullptr && (e[0] == '0' || e[0] == '\0')) return false;
        return tinycoder::dorygpu::available();
    }
}// namespace

namespace tinycoder {

    tinycoder::Array<float> Model::forwardDory2Gpu(const std::vector<int32_t> &tokens,
                                                   bool computeAllLogits) {
        if (!residentEnabled()) return {};
        if (tokens.empty()) return {};
        if (config_.maxSeqLen != 0 &&
            kvCache_.pos + tokens.size() > static_cast<size_t>(config_.maxSeqLen)) {
            // Leave the refusal to the CPU path so both report it the same way.
            return {};
        }
        bool ok = false;
        std::string err;
        auto &R = dorygpu::residentFor(*this, ok, err);
        if (!ok) {
            if (std::getenv("TINYCODER_DORY_DEBUG") != nullptr) {
                std::fprintf(stderr, "[dory] GPU unavailable: %s\n", err.c_str());
            }
            return {};
        }
        tinycoder::Array<float> logits(
                tinycoder::Shape{computeAllLogits ? tokens.size() : size_t{1},
                                 size_t{config_.vocabSize}});
        const int rc = dorygpu::enqueue(
                R, *this, tokens.data(), static_cast<uint32_t>(tokens.size()),
                static_cast<uint32_t>(kvCache_.pos), computeAllLogits,
                logits.data(), computeAllLogits ? static_cast<uint32_t>(tokens.size()) : 1u,
                err);
        if (rc == 1) {
            doryGpuRan_ = true;
            kvCache_.pos += tokens.size();
            return logits;
        }
        // A device failure after state was touched: drop the device session,
        // zero the host references and replay from position 0 on the CPU.
        std::fprintf(stderr, "[dory] GPU forward failed: %s (CPU replay)\n",
                     err.c_str());
        dorygpu::reset();
        for (auto &buf: doryConvState_) {
            std::fill(buf.begin(), buf.end(), 0.0f);
        }
        for (auto &state: doryGdnState_) {
            std::fill(state.begin(), state.end(), 0.0f);
        }
        kvCache_.pos = 0;
        forceCpuForward_ = true;
        return {};
    }

}// namespace tinycoder

#endif// USE_CUDA
