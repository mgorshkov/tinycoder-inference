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

#include "gpu/Gemma4Gpu.hpp"

#include <cstdio>
#include <cstdlib>

// Resident GPU decode for the gemma4 family (NVIDIA-Nemotron-3.5-Bolt).
//
// The whole-network state lives on the device (Gemma4Gpu.cu); this bridges it to
// Model::forward, which keeps the CPU loop as the fallback and as the reference
// the device path was built against.
//
// Return semantics match the deepseek2 resident path so the caller cannot tell
// them apart:
//   1  success, `logits` holds the result and the cache position has advanced
//   0  not available (nothing ran; the caller keeps the CPU path)
//  -1  a device failure after state was touched (the caller must NOT fall back)
namespace tinycoder::gemma4gpu {

    namespace {
        bool residentEnabled() {
            static const bool enabled = [] {
                const char *e = std::getenv("TINYCODER_GEMMA4_GPU");
                if (e != nullptr && (e[0] == '0' || e[0] == '\0')) return false;
                return available();
            }();
            return enabled;
        }

        void logPath(const char *path, const std::string &why) {
            if (std::getenv("TINYCODER_GEMMA4_DEBUG") == nullptr) return;
            std::fprintf(stderr, "[g4gpu] path=%s%s%s\n", path, why.empty() ? "" : " ",
                         why.c_str());
        }
    }// namespace

    /// One resident handle per process, keyed by the model it was built from: the
    /// weights are the model's, so a handle built for another checkpoint is
    /// rebuilt rather than reused.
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

}// namespace tinycoder::gemma4gpu

namespace tinycoder {

    tinycoder::Array<float> Model::forwardGemma4Gpu(const std::vector<int32_t> &tokens,
                                                    bool computeAllLogits) {
        if (!tinycoder::gemma4gpu::residentEnabled()) {
            tinycoder::gemma4gpu::logPath("cpu", "disabled by TINYCODER_GEMMA4_GPU");
            return {};
        }
        bool ok = false;
        std::string err;
        auto &R = tinycoder::gemma4gpu::residentFor(*this, ok, err);
        if (!ok) {
            tinycoder::gemma4gpu::logPath("cpu", err);
            return {};
        }
        tinycoder::Array<float> logits(
                tinycoder::Shape{computeAllLogits ? tokens.size() : size_t{1}, config_.vocabSize});
        // A prompt goes through the chunked prefill (whole 128-row tiles, int8Gemm
        // for the wide projections); a single decode step, or a caller that wants a
        // logit row per token, goes through the token path.  The prefill fills only
        // the last row, so returning it for an all-logits request would hand back
        // uninitialised rows.
        const int rc = (tokens.size() > 1 && !computeAllLogits)
                               ? tinycoder::gemma4gpu::enqueuePrefill(
                                         R, *this, tokens.data(),
                                         static_cast<uint32_t>(tokens.size()),
                                         static_cast<uint32_t>(kvCache_.pos),
                                         logits.data(), err)
                       : (tokens.size() > 1 && computeAllLogits)
                               ? tinycoder::gemma4gpu::enqueuePrefill(
                                         R, *this, tokens.data(),
                                         static_cast<uint32_t>(tokens.size()),
                                         static_cast<uint32_t>(kvCache_.pos),
                                         nullptr, err, true, logits.data())
                               : tinycoder::gemma4gpu::enqueueToken(
                                         R, *this, tokens.data(),
                                         static_cast<uint32_t>(tokens.size()),
                                         static_cast<uint32_t>(kvCache_.pos),
                                         computeAllLogits, logits.data(), err);
        if (rc == 1) {
            gemma4GpuRan_ = true;
            tinycoder::gemma4gpu::logPath("gpu", "");
            kvCache_.pos += tokens.size();
            return logits;
        }
        tinycoder::gemma4gpu::logPath("cpu", err);
        return {};
    }

}// namespace tinycoder
