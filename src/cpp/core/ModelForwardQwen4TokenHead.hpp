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

/*
 * TinyCoder -- qwen4exp token output head
 *
 * The per-token head mixer and LM head split out of ModelForwardQwen4.cpp for
 * the 2,000-line rule.  Included inside forwardQwen4's token loop after the
 * MTP capture, so the loop locals and the hcMix lambda remain in scope.
 *
 * The shared qwen4 Q6_K GPU head is opt-in (TINYCODER_QWEN4_GPU_HEAD=1).  A
 * preflight Refused recomputes the host headMix and runs the existing mm row;
 * a CUDA Error leaves the ordinary gpuFailed path and poisons the runtime.
 */
const auto headT0 = std::chrono::steady_clock::now();
const double headG0 = gpuMsTotal + gpuMsGathered;
#ifdef USE_CUDA
const bool gpuHead = gpu::qwen4GpuHeadUsable(
        qwen4GpuHeadRequested(), tokenDevFront, !qw4Dump.empty(), qw4Trace,
        !lmHead_.empty());
#endif
std::vector<float> headMix;
#ifdef USE_CUDA
if (gpuHead) {
    if (!hcMix(res.data(), qwen4OutputHcNorm, qwen4OutputHcDown,
               qwen4OutputHcUp, nullptr, nullptr, false)) {
        break;
    }
} else
#endif
{
    headMix.assign(H, 0.0f);
    if (!hcMix(res.data(), qwen4OutputHcNorm, qwen4OutputHcDown,
               qwen4OutputHcUp, headMix.data(), nullptr, true)) {
        break;
    }
}

if (!qw4Dump.empty()) {
    std::memcpy(qw4DumpHead.data() + ti * H, headMix.data(), H * sizeof(float));
}
const bool wantRow = computeAllLogits || ti + 1 == tokens.size();
if (wantRow) {
    float *row = logits.data() + (computeAllLogits ? ti * vocab : size_t(0));
#ifdef USE_CUDA
    if (gpuHead) {
        std::string herr;
        const auto hst = qwen4GpuLmHeadDev(
                qwen4GpuModel()->qwen4HcMixDevPtr(), 1, row, herr);
        if (hst == gpu::Qwen4LmHeadStatus::Ok) {
            static bool loggedGpuTokenHead = false;
            if (!loggedGpuTokenHead) {
                loggedGpuTokenHead = true;
                std::fprintf(stderr,
                             "[qwen4] gpu head: target token rows=1\n");
            }
            gpu::qwen4GpuHeadMarkPrepared();
            // The head's first use happens after this token's eager graph
            // warm.  Refresh the stored scratch signature while no graph is
            // built so the next token can capture against the head's current
            // stream scratch; once a graph exists, a head allocation must stay
            // detectable and drop it on the following token.
            if (gQ4TokenGraph.exec[0] == nullptr &&
                gQ4TokenGraph.exec[1] == nullptr &&
                gQ4TokenGraph.model == qwen4GpuModel() &&
                gQ4TokenGraph.owner == this) {
                gQ4TokenGraph.q4GraphScratchSignature =
                        qwen4GpuModel()->qwen4GraphScratchSignature();
            }
        } else if (hst == gpu::Qwen4LmHeadStatus::Refused) {
            static bool loggedTokenRefused = false;
            if (!loggedTokenRefused) {
                loggedTokenRefused = true;
                std::fprintf(stderr,
                             "[qwen4] gpu head: target token refused: %s\n",
                             herr.c_str());
            }
            // A deterministic refusal allocates nothing; settle the graph
            // gate so the token graph is not permanently disabled by a
            // cache-tight run.  Any later allocation still changes the
            // scratch signature and drops a captured graph.
            gpu::qwen4GpuHeadMarkPrepared();
            headMix.assign(H, 0.0f);
            if (!hcMix(res.data(), qwen4OutputHcNorm, qwen4OutputHcDown,
                       qwen4OutputHcUp, headMix.data(), nullptr, true)) {
                break;
            }
            if (!lmHead_.empty()) {
                mm(lmHead_, headMix.data(), row);
            } else {
                for (uint32_t id = 0; id < vocab; ++id) {
                    row[id] = quantizedEmbeddings_.dotRow(headMix.data(), id);
                }
            }
        } else {
            std::fprintf(stderr, "[qwen4] gpu head: target token error: %s\n",
                         herr.c_str());
            gpuFailed = true;
            gpu::qwen4TokenRuntimePoison();
            break;
        }
    } else
#endif
            if (!lmHead_.empty()) {
        mm(lmHead_, headMix.data(), row);
    } else {
        for (uint32_t id = 0; id < vocab; ++id) {
            row[id] = quantizedEmbeddings_.dotRow(headMix.data(), id);
        }
    }
}

if (gpuProf && tokens.size() == 1) {
    dHeadWallMs += std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - headT0)
                           .count();
    dHeadGpuMs += (gpuMsTotal + gpuMsGathered) - headG0;
}
