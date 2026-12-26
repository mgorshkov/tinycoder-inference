/*
 ⚡ TinyCoder AI

 Copyright (c) 2026 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)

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

#include "gpu/MuseGpu.hpp"

#include <cstdio>
#include <cstdlib>

namespace tinycoder::musegpu {

    namespace {
        bool residentEnabled() {
            static const bool enabled = [] {
                // The global CPU switch (TINYCODER_GPU=0) must disable every
                // resident GPU path, not only the dense qwen2 adapter; the CPU
                // benchmark and the CPU text-gate row rely on it.
                const char *g = std::getenv("TINYCODER_GPU");
                if (g != nullptr && (g[0] == '0' || g[0] == '\0')) return false;
                const char *e = std::getenv("TINYCODER_MUSE_GPU");
                if (e != nullptr && (e[0] == '0' || e[0] == '\0')) return false;
                return available();
            }();
            return enabled;
        }

        Resident &residentFor(const Model &m, bool &ok, std::string &err) {
            static Resident R;
            static const void *owner = nullptr;
            if (owner != &m || !R.built) {
                if (R.built) clear(R);
                if (!build(R, m, err)) {
                    ok = false;
                    return R;
                }
                owner = &m;
            }
            ok = true;
            return R;
        }
    }// namespace

}// namespace tinycoder::musegpu

namespace tinycoder {

    tinycoder::Array<float> Model::forwardMuseGpu(const std::vector<int32_t> &tokens,
                                                  bool computeAllLogits) {
        if (!tinycoder::musegpu::residentEnabled()) return {};
        bool ok = false;
        std::string err;
        auto &R = tinycoder::musegpu::residentFor(*this, ok, err);
        if (!ok) {
            if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr)
                std::fprintf(stderr, "[musegpu] fallback to CPU: %s\n", err.c_str());
            return {};
        }
        tinycoder::Array<float> logits(
                tinycoder::Shape{computeAllLogits ? tokens.size() : size_t{1}, config_.vocabSize});
        const int rc =
                (tokens.size() > 1 && !computeAllLogits)
                        ? tinycoder::musegpu::enqueuePrefill(
                                  R, *this, tokens.data(),
                                  static_cast<uint32_t>(tokens.size()),
                                  static_cast<uint32_t>(kvCache_.pos), logits.data(), err)
                : (tokens.size() > 1 && computeAllLogits)
                        ? tinycoder::musegpu::enqueuePrefill(
                                  R, *this, tokens.data(),
                                  static_cast<uint32_t>(tokens.size()),
                                  static_cast<uint32_t>(kvCache_.pos), nullptr, err, true,
                                  logits.data())
                        : tinycoder::musegpu::enqueueToken(
                                  R, *this, tokens.data(),
                                  static_cast<uint32_t>(tokens.size()),
                                  static_cast<uint32_t>(kvCache_.pos), computeAllLogits,
                                  logits.data(), err);
        if (rc == 1) {
            museGpuRan_ = true;
            kvCache_.pos += tokens.size();
            return logits;
        }
        if (std::getenv("TINYCODER_MUSE_DEBUG") != nullptr)
            std::fprintf(stderr, "[musegpu] path failed: %s\n", err.c_str());
        return {};
    }

}// namespace tinycoder

#else

namespace tinycoder {

    tinycoder::Array<float> Model::forwardMuseGpu(const std::vector<int32_t> &,
                                                  bool) {
        return {};
    }

}// namespace tinycoder

#endif
