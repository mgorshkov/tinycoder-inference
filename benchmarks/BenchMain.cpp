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
#include "TinyCoderVersion.hpp"

// -----------------------------------------------------------------------------
// tinycoder_bench — prefill/generation benchmark.
//
// Usage:
//   tinycoder_bench [--model <path>] [--n-prompts 512] [--n-gen 128]
//                   [--reps 5] [--threads N]
//   TINYCODER_THREADS=N env var is honored by ThreadPool::recommendedThreadCount.
//   TINYCODER_TOKEN_TIMES=1 prints per-token decode ms (tagged [tg-times]).
// -----------------------------------------------------------------------------

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "Model.hpp"
#include "ModelConfig.hpp"
#include "PhysicsCheck.hpp"
#include "SpeculativeDecode.hpp"
#include "ThreadPool.hpp"
#include "gpu/GpuCaps.hpp"

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

#include <filesystem>

namespace {

    struct BenchOpts {
        std::string modelPath;
        int32_t nPrompts = 512;// prompt token count
        int32_t nGen = 128;    // generated token count
        int32_t reps = 5;      // warm repeats
        int32_t threads = 0;   // 0 = recommendedThreadCount()
        uint32_t ctx = 0;      // --ctx: requested window, 0 = auto (2048)
        int forceGpu = -1;     // --gpu = 1, --cpu/--no-gpu = 0, unset = -1
        bool printCaps = false;// --print-caps: device + policy, then exit
        double paramsB = 0.0;  // --params-b: model params (billions) for the TFLOPS check
        // --prompt-text: tokenise this text instead of the deterministic random
        // prompt (the canonical protocol leaves it empty).  Exists so the
        // speculative-decoding speedup can be measured on code-like text with
        // repeated n-grams.  The random prompt can also produce N-gram matches;
        // Qwen4 speculation is disabled until its greedy parity is fixed, so its
        // decode is single-token.
        std::string promptText;
        // --prompt-ids: read whitespace-separated token ids instead of the
        // deterministic random prompt or --prompt-text.  --dump-prompt writes
        // the current default prompt and exits before loading a model.
        std::string promptIdsPath;
        std::string dumpPromptPath;
        // --active-b: bytes (GB) streamed per token.  For an MoE, only the routed
        // experts are read, so the checkpoint size overstates decode traffic by the
        // expert ratio and the bandwidth ceiling then reads as "IMPOSSIBLE" on a
        // correct run.  Supplying this replaces the checkpoint size in that check.
        double activeGB = 0.0;
    };

    double nowMs() {
        return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
    }

    // Sample standard deviation (n-1 denominator).  Callers must not print a
    // numeric spread for fewer than two samples; spreadText reports it as n/a.
    double sampleStdev(const std::vector<double> &values) {
        if (values.size() < 2) return 0.0;
        double mean = 0.0;
        for (double v: values) mean += v;
        mean /= static_cast<double>(values.size());
        double var = 0.0;
        for (double v: values) var += (v - mean) * (v - mean);
        var /= static_cast<double>(values.size() - 1);
        return std::sqrt(var);
    }

    std::vector<int32_t> buildPrompt(int32_t nTokens) {
        std::vector<int32_t> t;
        t.reserve(nTokens);
        uint64_t s = 0x5EED123456789ULL;
        for (int32_t i = 0; i < nTokens; ++i) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            // BPE ids in the low range (safe general-token range, avoids special
            // tokens that may be filtered).
            t.push_back(static_cast<int32_t>(s % 3000) + 10);
        }
        return t;
    }

    // Greedy argmax over the full vocabulary.  This runs INSIDE the timed
    // decode region (once per generated token), so it is part of the measured
    // tg128 the way llama-bench's device-side argmax is part of its number: a
    // scalar branch-per-element pass over 248k floats cost a visible fraction
    // of a 7.6 ms token.  Ties keep the first (lowest) index, like the scalar
    // loop this replaces.
    int32_t argmaxTop(const float *logits, int32_t vocabSize) {
#if defined(__AVX2__)
        // TINYCODER_ARGMAX_SCALAR=1 takes the scalar loop below, so the two
        // can be diffed on the same checkpoint (TINYCODER_DUMP_TOKENS=1).
        static const bool scalarOnly = [] {
            const char *e = std::getenv("TINYCODER_ARGMAX_SCALAR");
            return e != nullptr && e[0] != '0';
        }();
        if (!scalarOnly) {
            int32_t best = 0;
            float bestVal = logits[0];
            int32_t i = 0;
            if (vocabSize >= 8) {
                __m256 vMax = _mm256_loadu_ps(logits);
                __m256i vIdx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                __m256i vBestIdx = vIdx;
                const __m256i eight = _mm256_set1_epi32(8);
                for (i = 8; i + 8 <= vocabSize; i += 8) {
                    // Advance the index vector BEFORE the blend: it must hold
                    // this block's indices, not the previous block's.
                    vIdx = _mm256_add_epi32(vIdx, eight);
                    const __m256 v = _mm256_loadu_ps(logits + i);
                    const __m256 mask = _mm256_cmp_ps(v, vMax, _CMP_GT_OQ);
                    vMax = _mm256_blendv_ps(vMax, v, mask);
                    vBestIdx = _mm256_blendv_epi8(
                            vBestIdx, vIdx, _mm256_castps_si256(mask));
                }
                alignas(32) float vals[8];
                alignas(32) int32_t idxs[8];
                _mm256_store_ps(vals, vMax);
                _mm256_store_si256(reinterpret_cast<__m256i *>(idxs), vBestIdx);
                bestVal = vals[0];
                best = idxs[0];
                for (int k = 1; k < 8; ++k) {
                    // Equal values keep the smaller token id, matching the
                    // scalar loop below.  Expressed without a float == so the
                    // exact-tie test cannot be mistaken for an epsilon compare.
                    const bool equal = !(vals[k] < bestVal) && !(bestVal < vals[k]);
                    if (vals[k] > bestVal || (equal && idxs[k] < best)) {
                        bestVal = vals[k];
                        best = idxs[k];
                    }
                }
            }
            for (; i < vocabSize; ++i) {
                if (logits[i] > bestVal) {
                    bestVal = logits[i];
                    best = i;
                }
            }
            return best;
        }
#endif
        int32_t best = 0;
        float bestVal = logits[0];
        for (int32_t i = 1; i < vocabSize; ++i) {
            if (logits[i] > bestVal) {
                bestVal = logits[i];
                best = i;
            }
        }
        return best;
    }

    int32_t argmaxScalar(const float *logits, int32_t vocabSize) {
        int32_t best = 0;
        float bestVal = logits[0];
        for (int32_t i = 1; i < vocabSize; ++i) {
            if (logits[i] > bestVal) {
                bestVal = logits[i];
                best = i;
            }
        }
        return best;
    }

    struct RepResult {
        double ms = 0.0;   // decode loop wall time (excludes prefill)
        int32_t tokens = 0;// generated tokens this rep
        // false when the forward refused or produced no logits: the rep timed
        // nothing, and a row built from it would be a number with no work
        // behind it (the 19 GB OOM printed pp512 2752.7 tok/s this way).
        bool ok = true;
    };

    // TINYCODER_TOKEN_TIMES=1: per-token decode timing. One summary line answers
    // "is this run cold or just slow": first tokens slow and later tokens steady
    // means a one-time cost inside the timed region (lazy kernel build, allocator
    // growth, first touch); every token uniformly slow means clocks/bandwidth.
    // The full series is emitted too so a run can be re-plotted or diffed.
    void reportTokenTimes(const char *label, const std::vector<double> &ms) {
        if (ms.empty()) return;
        std::vector<double> sorted = ms;
        std::sort(sorted.begin(), sorted.end());
        auto pct = [&sorted](double p) {
            const size_t i = static_cast<size_t>(p * static_cast<double>(sorted.size() - 1) + 0.5);
            return sorted[i];
        };
        double mean = 0.0;
        for (double v: ms) mean += v;
        mean /= static_cast<double>(ms.size());
        const size_t window = std::min<size_t>(5, ms.size());
        const size_t nf = window;
        const size_t nl = window;
        double first = 0.0, last = 0.0;
        for (size_t i = 0; i < nf; ++i) first += ms[i];
        for (size_t i = ms.size() - nl; i < ms.size(); ++i) last += ms[i];
        first /= static_cast<double>(nf);
        last /= static_cast<double>(nl);
        std::fprintf(stderr,
                     "[tg-times] %s: n=%zu mean=%.2f ms p50=%.2f p95=%.2f max=%.2f "
                     "first%zu=%.2f last%zu=%.2f\n",
                     label, ms.size(), mean, pct(0.50), pct(0.95), sorted.back(),
                     nf, first, nl, last);
        std::fprintf(stderr, "[tg-times] %s series_ms=", label);
        for (double v: ms) std::fprintf(stderr, "%.2f,", v);
        std::fprintf(stderr, "\n");
    }

    // Prefill (untimed), then decode
    // nGen tokens greedily, timing ONLY the decode loop.
    RepResult runOneRep(tinycoder::Model &model, const std::vector<int32_t> &prompt,
                        int32_t nGen, double &prefillMsOut,
                        const int32_t vocabSize, const char *label = "") {
        // Resolve and build the DFlash path before the timed region. The
        // one-time engine build and target copies must not enter pp/tg.
        struct DflashCaptureGuard {
            tinycoder::Model *m = nullptr;
            explicit DflashCaptureGuard(tinycoder::Model *model) : m(model) {}
            ~DflashCaptureGuard() {
                if (m != nullptr) m->setDflashCapture(false);
            }
            DflashCaptureGuard(const DflashCaptureGuard &) = delete;
            DflashCaptureGuard &operator=(const DflashCaptureGuard &) = delete;
        };
        model.setDflashCapture(false);
        DflashCaptureGuard dflashGuard(&model);
        const tinycoder::spec::DraftConfig specCfg =
                tinycoder::spec::draftConfigFromEnv();
        // Match ModelGeneration: DFlash is explicit-only.  Auto resolves to the
        // n-gram drafter and must not build the DFlash engine or reserve its
        // memory before the timed region.
        const bool dflashWanted =
                specCfg.enabled && specCfg.drafter == tinycoder::spec::Drafter::Dflash;
        bool dflashReady = false;
        if (dflashWanted) {
            dflashReady = model.setDflashCapture(true);
        } else {
            model.setDflashCapture(false);
        }
        const tinycoder::spec::DraftSelection selection =
                tinycoder::spec::selectDraftBackend(
                        specCfg, model.speculativeSupported(),
                        model.speculativeDefaultEnabled(), dflashReady,
                        model.mtpAvailable());
        bool specOn = selection.specOn;
        const bool useDflash = selection.useDflash;
        bool useMtp = selection.useMtp;
        const bool allowNgram = selection.allowNgram;
        const char *requested = "auto";
        switch (specCfg.drafter) {
            case tinycoder::spec::Drafter::Ngram:
                requested = "ngram";
                break;
            case tinycoder::spec::Drafter::Mtp:
                requested = "mtp";
                break;
            case tinycoder::spec::Drafter::Dflash:
                requested = "dflash";
                break;
            case tinycoder::spec::Drafter::Auto:
            default:
                break;
        }
        const char *actual = "off";
        if (!specCfg.enabled) actual = "off";
        else if (!specOn)
            actual = "off";
        else if (useDflash)
            actual = "dflash";
        else if (useMtp)
            actual = "mtp";
        else if (allowNgram)
            actual = "ngram";
        else
            actual = "none";
        std::fprintf(stderr, "[bench] drafter requested=%s actual=%s\n", requested,
                     actual);
        model.setMtpCapture(useMtp);
        // Prefill on a cleared cache, timed separately as a diagnostic
        // (EXCLUDED from the decode rate).
        model.clearKVCache();
        auto t0 = nowMs();
        auto logits = model.forward(prompt, false);
        auto t1 = nowMs();
        prefillMsOut = t1 - t0;

        // A forward that refuses (does not fit the window, or a path that fails)
        // returns an empty array.  Dereferencing it crashed the bench inside
        // argmaxTop and the SIGSEGV then read as "the engine crashed" rather than
        // "the engine declined" -- report it, and let the caller count the row as
        // failed instead of measuring garbage.
        if (logits.size() < static_cast<size_t>(vocabSize)) {
            fprintf(stderr, "\n[bench] forward refused (%s): empty logits for %d tokens\n",
                    model.contextFull() ? "prompt does not fit the window"
                                        : "no logits produced",
                    (int) prompt.size());
            return RepResult{0.0, 0, false};// refused: no tokens, nothing timed
        }

        // Decode loop — THE measured region.
        // The engine writes logits only for the last prompt row (the other rows
        // of the [seqLen, vocabSize] array are uninitialised), so the first
        // generated token comes from the LAST row.  Reading row 0 sampled
        // uninitialised memory for every prompt longer than one token; on a
        // MoE that token decides the expert routing of the whole decode.
        double tDec0 = nowMs();
        int32_t tok = argmaxTop(logits.data() + (logits.size() - vocabSize),
                                vocabSize);
        // TINYCODER_DUMP_TOKENS=1: print the greedy continuation so an A/B of
        // two execution paths can be diffed token-for-token.
        const char *dumpTok = std::getenv("TINYCODER_DUMP_TOKENS");
        const bool dump = dumpTok != nullptr && dumpTok[0] != '\0' &&
                          dumpTok[0] != '0';
        const char *timesTok = std::getenv("TINYCODER_TOKEN_TIMES");
        const bool tokenTimes = timesTok != nullptr && timesTok[0] != '\0' &&
                                timesTok[0] != '0';
        std::vector<double> tokenMs;
        if (tokenTimes) tokenMs.reserve(static_cast<size_t>(nGen));
        std::vector<int32_t> dumped;
        if (dump) dumped.push_back(tok);
        const bool specDbg = std::getenv("TINYCODER_SPEC_DBG") != nullptr;
        // ---- Speculative decode (greedy) ----
        // The pending token `tok` is already generated and not yet fed.  A
        // suffix-lookup draft proposes K following tokens; ONE multi-token
        // forward over [tok, draft...] with computeAllLogits=true yields the
        // logits row after tok (verify draft[0]) ... and a final row (bonus
        // token when every draft was accepted).  Rejected drafts are rolled
        // back from the KV cache with Model::truncateKVCache.
        std::vector<int32_t> specHistory;
        if (specOn) {
            specHistory.reserve(prompt.size() + static_cast<size_t>(nGen) + 1);
            specHistory.insert(specHistory.end(), prompt.begin(), prompt.end());
            specHistory.push_back(tok);
        }
        if (specOn && useMtp) {
            (void) model.mtpSyncCommitted(prompt.size());
        }
        int32_t gen = 0;
        while (gen < nGen) {
            std::vector<int32_t> draft;
            if (specOn) {
                const int32_t remaining = nGen - gen;
                const size_t windowRoom =
                        model.config().maxSeqLen > model.kvCacheSize()
                                ? model.config().maxSeqLen - model.kvCacheSize()
                                : 0;
                uint32_t k = useDflash ? specCfg.dflashMaxDraft : specCfg.maxDraft;
                if (remaining <= 1) {
                    k = 0;
                } else if (static_cast<int32_t>(k) + 1 > remaining) {
                    k = static_cast<uint32_t>(remaining - 1);
                }
                if (static_cast<size_t>(k) + 1 > windowRoom) {
                    k = windowRoom > 0 ? static_cast<uint32_t>(windowRoom - 1) : 0;
                }
                if (k > 0) {
                    if (useDflash) {
                        draft = model.dflashDraft(tok, k);
                    } else if (useMtp && model.mtpAvailable()) {
                        draft = model.mtpDraft(tok, k);
                    }
                    if (draft.empty() && allowNgram) {
                        draft = tinycoder::spec::ngramDraft(
                                specHistory, k, specCfg.minMatch, specCfg.maxMatch);
                    }
                }
            }
            if (draft.empty()) {
                const double tTok0 = tokenTimes ? nowMs() : 0.0;
                logits = model.forward({tok}, false);
                // A decode forward can be refused too (GPU OOM / poisoned
                // runtime after a CUDA fault).  Reading argmaxTop on its empty
                // array dereferences null; report the refusal instead of a
                // SIGSEGV after "forward refused".
                if (logits.size() < static_cast<size_t>(vocabSize)) {
                    std::fprintf(stderr,
                                 "\n[bench] forward refused during decode step "
                                 "%d: empty logits\n",
                                 gen + 1);
                    return RepResult{0.0, gen, false};
                }
                if (specOn && useMtp) {
                    (void) model.mtpSyncCommitted(1);
                }
                tok = argmaxTop(logits.data(), vocabSize);
                if (const char *ac = std::getenv("TINYCODER_ARGMAX_CHECK");
                    ac != nullptr && ac[0] != '0') {
                    const int32_t ref = argmaxScalar(logits.data(), vocabSize);
                    if (ref != tok)
                        std::fprintf(stderr,
                                     "[argmax] MISMATCH simd=%d scalar=%d\n", tok,
                                     ref);
                }
                ++gen;
                if (specOn) specHistory.push_back(tok);
                if (dump) dumped.push_back(tok);
                if (tokenTimes) tokenMs.push_back(nowMs() - tTok0);
                continue;
            }
            const double tStep0 = tokenTimes || specDbg ? nowMs() : 0.0;
            const double dbgT0 = specDbg ? nowMs() : 0.0;
            const size_t posBefore = model.kvCacheSize();
            std::vector<int32_t> verify;
            verify.reserve(draft.size() + 1);
            verify.push_back(tok);
            verify.insert(verify.end(), draft.begin(), draft.end());
            // Hybrid recurrent models need a state snapshot for rollback.
            model.saveRecurrentSnapshot();
            tinycoder::Array<float> all = model.forward(verify, true);
            if (all.size() < verify.size() * static_cast<size_t>(vocabSize)) {
                // Verification refused (window full / GPU fault).  forward()
                // leaves the position untouched on refusal; disable speculation
                // and continue with the single-token loop.
                model.truncateKVCache(posBefore);
                model.setDflashCapture(false);
                specOn = false;
                continue;
            }
            const uint32_t K = static_cast<uint32_t>(draft.size());
            uint32_t acc = 0;
            while (acc < K &&
                   argmaxTop(all.data() + static_cast<size_t>(acc) * vocabSize,
                             vocabSize) == draft[acc]) {
                ++acc;
            }
            const bool rejected = acc < K;
            const size_t committed = tinycoder::spec::committedRowsAfterVerify(
                    rejected, false, static_cast<size_t>(acc),
                    static_cast<size_t>(K));
            if (specOn && useDflash) {
                if (!model.dflashSyncCommitted(committed)) {
                    model.setDflashCapture(false);
                    specOn = false;
                }
            }
            if (specOn && useMtp) {
                (void) model.mtpSyncCommitted(committed);
            }
            int32_t nextTok;
            if (acc < K) {
                nextTok = argmaxTop(all.data() + static_cast<size_t>(acc) * vocabSize,
                                    vocabSize);
                model.truncateKVCache(posBefore + 1 + acc);
            } else {
                nextTok = argmaxTop(all.data() + static_cast<size_t>(K) * vocabSize,
                                    vocabSize);
                model.clearRecurrentSnapshot();
            }
            const uint32_t produced = acc + 1;
            if (specDbg) {
                std::fprintf(stderr, "[spec] K=%u acc=%u produced=%u stepMs=%.2f\n",
                             K, acc, produced, nowMs() - dbgT0);
            }
            for (uint32_t j = 0; j < acc; ++j) {
                if (dump) dumped.push_back(draft[j]);
                if (specOn) specHistory.push_back(draft[j]);
            }
            if (dump) dumped.push_back(nextTok);
            if (specOn) specHistory.push_back(nextTok);
            gen += static_cast<int32_t>(produced);
            tok = nextTok;
            if (tokenTimes) {
                const double stepMs = nowMs() - tStep0;
                for (uint32_t j = 0; j < produced; ++j)
                    tokenMs.push_back(stepMs / static_cast<double>(produced));
            }
        }
        if (dump) {
            std::fprintf(stderr, "[tokens]");
            for (int32_t t: dumped) std::fprintf(stderr, " %d", t);
            std::fprintf(stderr, "\n");
        }
        double tDec1 = nowMs();
        if (tokenTimes) reportTokenTimes(label, tokenMs);

        RepResult r;
        r.ms = tDec1 - tDec0;
        r.tokens = gen;
        return r;
    }

    /// Device facts the check below needs.  A CUDA build fills them; a CPU-only
    /// build leaves them zero and the checks say so instead of dividing by zero.
    struct DeviceFacts {
        bool have = false;
        std::string name;
        int cc = 0;
        int sms = 0;
        int roofGbps = 0;
        int int8Tops = 0;
        bool mig = false;
        bool integrated = false;
        int driverVer = 0;
        int runtimeVer = 0;
    };

    DeviceFacts queryDevice() {
        DeviceFacts d;
#ifdef USE_CUDA
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return d;
        cudaDeviceProp props{};
        if (cudaGetDeviceProperties(&props, dev) != cudaSuccess) return d;
        d.have = true;
        d.name = props.name;
        d.cc = props.major * 100 + props.minor * 10;
        d.sms = props.multiProcessorCount;
        d.mig = std::strstr(props.name, "MIG") != nullptr;
        {
            int integ = 0;
            if (cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev) ==
                cudaSuccess) {
                d.integrated = integ != 0;
            }
        }
        (void) cudaDriverGetVersion(&d.driverVer);
        (void) cudaRuntimeGetVersion(&d.runtimeVer);
        d.roofGbps = tinycoder::gpu::memoryRoofGbpsForName(props.name, d.cc);
        d.int8Tops = tinycoder::gpu::archInt8Tops(d.cc);
#endif
        return d;
    }

    std::string cudaVersionText(int v) {
        if (v <= 0) return "unknown";
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%d.%d", v / 1000, (v % 1000) / 10);
        return buf;
    }

    /// Bytes the checkpoint occupies on disk: a file's size, or the sum of a
    /// checkpoint directory's files.  This is an UPPER BOUND on what a decode
    /// step can stream, which is why the physics check only calls something
    /// impossible above 2x (see AGENTS.md).
    uint64_t checkpointBytes(const std::string &path) {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (fs::is_regular_file(path, ec)) {
            const auto sz = fs::file_size(path, ec);
            return ec ? 0ull : static_cast<uint64_t>(sz);
        }
        uint64_t total = 0;
        if (fs::is_directory(path, ec)) {
            for (const auto &e: fs::recursive_directory_iterator(path, ec)) {
                if (ec) break;
                if (e.is_regular_file(ec)) total += static_cast<uint64_t>(e.file_size(ec));
            }
        }
        return total;
    }

    /// One line per measurement that says whether the number is physically
    /// possible on THIS card.  Absolute tok/s cannot catch a forward that
    /// skipped work (the 2 184 tok/s issue-16 run was 19x the card's roof); this
    /// can.  Returns 2 for impossible, 1 for above-a-ceiling, 0 for ok.
    int physicsVerdict(const char *what, double implied, int ceiling, bool hardTwice) {
        const int verdict = tinycoder::bench::benchPhysicsVerdict(implied, ceiling, hardTwice);
        const double pct = ceiling > 0 ? 100.0 * implied / ceiling : 0.0;
        std::printf("[bench] physics: %s implied %.1f of %d (%0.0f%%) %s\n", what,
                    implied, ceiling, pct,
                    verdict == 2 ? "IMPOSSIBLE" : (verdict == 1 ? "WARN" : "ok"));
        return verdict;
    }

    void printUsage(const char *argv0) {
        std::fprintf(stderr,
                     "Usage: %s [options]\n"
                     "  --model <path>   GGUF model (default: $TINYCODER_MODEL_PATH)\n"
                     "  --n-prompts N    prompt token count (default 512)\n"
                     "  --n-gen N        generated token count (default 128)\n"
                     "  --reps N         warm repeat count (default 5)\n"
                     "  --threads N      thread pool size (default: logical CPUs)\n"
                     "  --ctx N          context window in tokens (default 0 = auto, 2048;\n"
                     "                   granted = min(request, model max, what fits))\n"
                     "  --params-b N     model parameters in billions (e.g. 9, 27). Enables\n"
                     "                   the prefill TFLOPS check against the card's int8\n"
                     "                   ceiling; without it only the decode check runs\n"
                     "  --print-caps     print the device, the roof and the dispatch policy\n"
                     "                   as one machine-readable line, then exit\n"
                     "  --version        print the project version and exit\n"
                     "  --prompt-text T  tokenise T as the prompt (for measuring speculative\n"
                     "                   decoding on repetitive/code-like text)\n"
                     "  --prompt-ids F   read whitespace-separated token ids from F as the prompt\n"
                     "  --dump-prompt F  write the default prompt token ids to F and exit\n"
                     "  --gpu            use the CUDA offload engine (the default in a CUDA\n"
                     "                   build; overrides TINYCODER_GPU=0)\n"
                     "  --cpu, --no-gpu  force the CPU path (CPU baseline of the same run)\n"
                     "  Exit 3           a number came out above this card's physical\n"
                     "                   ceiling (no kernel did the work): not a result\n"
                     "  TINYCODER_TOKEN_TIMES=1  print per-token decode ms tagged\n"
                     "                   [tg-times] (cold/warm diagnosis: first tokens vs rest)\n"
#ifndef USE_CUDA
                     "                   NOTE: this binary was built WITHOUT CUDA, so --gpu\n"
                     "                   is unavailable: reconfigure with -DENABLE_CUDA=ON\n"
                     "                   (the default when nvcc is installed)\n"
#endif
                     ,
                     argv0);
    }

}// namespace

int main(int argc, char **argv) {
    if (tinycoder::handleVersionOption(argc, argv)) return 0;
    BenchOpts opt;
    for (int i = 1; i < argc; ++i) {
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", argv[i]);
                std::exit(2);
            }
            return argv[++i];
        };
        if (std::strcmp(argv[i], "--model") == 0) {
            opt.modelPath = next();
        } else if (std::strcmp(argv[i], "--n-prompts") == 0) {
            opt.nPrompts = std::atoi(next().c_str());
        } else if (std::strcmp(argv[i], "--ctx") == 0) {
            opt.ctx = static_cast<uint32_t>(std::atoi(next().c_str()));
        } else if (std::strcmp(argv[i], "--n-gen") == 0) {
            opt.nGen = std::atoi(next().c_str());
        } else if (std::strcmp(argv[i], "--reps") == 0) {
            opt.reps = std::atoi(next().c_str());
        } else if (std::strcmp(argv[i], "--threads") == 0) {
            opt.threads = std::atoi(next().c_str());
        } else if (std::strcmp(argv[i], "--print-caps") == 0) {
            opt.printCaps = true;
        } else if (std::strcmp(argv[i], "--prompt-text") == 0) {
            opt.promptText = next();
        } else if (std::strcmp(argv[i], "--prompt-ids") == 0) {
            opt.promptIdsPath = next();
        } else if (std::strcmp(argv[i], "--dump-prompt") == 0) {
            opt.dumpPromptPath = next();
        } else if (std::strcmp(argv[i], "--params-b") == 0) {
            opt.paramsB = std::atof(next().c_str());
        } else if (std::strcmp(argv[i], "--active-gb") == 0) {
            opt.activeGB = std::atof(next().c_str());
        } else if (std::strcmp(argv[i], "--gpu") == 0) {
            // Accepted in every build on purpose: "unknown option: --gpu" is what
            // a CPU-only binary used to say, and it reads like a typo rather than
            // "this build has no offload engine".  The clear error comes below.
            opt.forceGpu = 1;
        } else if (std::strcmp(argv[i], "--cpu") == 0 ||
                   std::strcmp(argv[i], "--no-gpu") == 0) {
            opt.forceGpu = 0;
        } else if (std::strcmp(argv[i], "-h") == 0 ||
                   std::strcmp(argv[i], "--help") == 0) {
            printUsage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 2;
        }
    }

    if (opt.modelPath.empty()) {
        const char *env = std::getenv("TINYCODER_MODEL_PATH");
        if (env != nullptr && env[0] != '\0') {
            opt.modelPath = env;
        } else {
            opt.modelPath = "/data/models/qwen/qwen2.5-coder-1.5b-instruct-q2_k.gguf";
        }
    }
    if (opt.modelPath.empty()) {
        opt.modelPath = "/data/models/qwen/qwen2.5-coder-1.5b-instruct-q2_k.gguf";
    }
    if (opt.forceGpu == 1) {
#ifdef USE_CUDA
        // The default in a CUDA build; --gpu also overrides a TINYCODER_GPU=0
        // opt-out.  Must happen before Model::load() so weights are uploaded
        // once, at first forward.
        std::fprintf(stderr, "[bench] CUDA offload engine requested\n");
        setenv("TINYCODER_GPU", "1", 1);
#else
        std::fprintf(stderr,
                     "[bench] --gpu needs a CUDA build, and this binary has none: "
                     "reconfigure with -DENABLE_CUDA=ON (the default when nvcc is "
                     "installed) and rebuild.\n");
        return 2;
#endif
    } else if (opt.forceGpu == 0) {
        // CPU baseline of the same run: the engine reads this at load time.
        std::fprintf(stderr, "[bench] CPU path forced (no GPU offload)\n");
        setenv("TINYCODER_GPU", "0", 1);
    }
    if (opt.reps < 1) opt.reps = 1;

    if (!opt.dumpPromptPath.empty()) {
        if (!opt.promptIdsPath.empty() || !opt.promptText.empty()) {
            std::fprintf(stderr,
                         "--dump-prompt cannot be combined with --prompt-ids or "
                         "--prompt-text\n");
            return 2;
        }
        std::ofstream f(opt.dumpPromptPath);
        if (!f) {
            std::fprintf(stderr, "cannot write prompt file: %s\n",
                         opt.dumpPromptPath.c_str());
            return 2;
        }
        const std::vector<int32_t> prompt = buildPrompt(opt.nPrompts);
        for (const int32_t t: prompt) f << t << '\n';
        std::fprintf(stderr, "[bench] wrote %d prompt tokens to %s\n",
                     static_cast<int>(prompt.size()),
                     opt.dumpPromptPath.c_str());
        return 0;
    }
    if (!opt.promptIdsPath.empty() && !opt.promptText.empty()) {
        std::fprintf(stderr,
                     "--prompt-ids and --prompt-text are mutually exclusive\n");
        return 2;
    }

    // What card is this, and what may it do differently?  A benchmark that does
    // not say is a number nobody can reproduce: sm_75 alone is a 616 GB/s 2080 Ti
    // and a 320 GB/s T4, and sm_80 is a 1 555 GB/s A100 40 GB and a 2 039 GB/s
    // A100 80 GB.
    const DeviceFacts dev = queryDevice();
    if (dev.have) {
        const tinycoder::gpu::GpuCaps caps = tinycoder::gpu::gpuCaps();
        const tinycoder::gpu::ArchPolicy pol = tinycoder::gpu::archPolicyForCc(caps.cc);
        char int8Ceiling[32];
        const char *int8CeilingText = tinycoder::gpu::int8TopsLabel(
                dev.int8Tops, int8Ceiling, sizeof(int8Ceiling));
        std::fprintf(stderr,
                     "[bench] device: %s | sm_%d.%d | %d SMs | %s%s | driver CUDA %s, "
                     "runtime %s | roof %d GB/s | int8 ceiling %s\n",
                     dev.name.c_str(), dev.cc / 100, (dev.cc % 100) / 10, dev.sms,
                     dev.mig ? "MIG instance" : "full device",
                     dev.integrated ? ", unified memory" : "",
                     cudaVersionText(dev.driverVer).c_str(),
                     cudaVersionText(dev.runtimeVer).c_str(), dev.roofGbps,
                     int8CeilingText);
        std::fprintf(stderr,
                     "[bench] policy: iq-int8=%d iq2xs-int8=%d twin-skip=%d "
                     "sm86-table=%d (dispatch answers for sm_%d.%d)\n",
                     pol.iqQuantInt8 ? 1 : 0, pol.iq2xsInt8 ? 1 : 0,
                     pol.twinSkip ? 1 : 0, pol.sm86ShapeTable ? 1 : 0, caps.cc / 100,
                     (caps.cc % 100) / 10);
    } else {
        std::fprintf(stderr, "[bench] device: none visible (CPU-only run)\n");
    }

    if (opt.printCaps) {
        // One line, greppable, consumed by scripts/gpu_receipt.sh: the roof and
        // the ceiling live in GpuCaps.hpp so the receipt does not carry a second
        // copy of the table that can drift from the engine's.
#ifdef TINYCODER_CUDA_ARCHS
        const char *carried = TINYCODER_CUDA_ARCHS;
#else
        const char *carried = "unknown";
#endif
        const int cc = tinycoder::gpu::gpuCaps().cc;
        const tinycoder::gpu::ArchPolicy pol = tinycoder::gpu::archPolicyForCc(cc);
        std::printf(
                "[bench] caps: name=\"%s\" cc=%d sms=%d driver=%s runtime=%s "
                "arches=%s mig=%d integrated=%d roof_gbps=%d int8_tops=%d "
                "policy=%d%d%d%d\n",
                dev.name.c_str(), cc, dev.sms,
                cudaVersionText(dev.driverVer).c_str(),
                cudaVersionText(dev.runtimeVer).c_str(), carried, dev.mig ? 1 : 0,
                dev.integrated ? 1 : 0, dev.roofGbps, dev.int8Tops,
                pol.iqQuantInt8 ? 1 : 0, pol.iq2xsInt8 ? 1 : 0,
                pol.twinSkip ? 1 : 0, pol.sm86ShapeTable ? 1 : 0);
        return 0;
    }

    // Device bytes before the weights land, so the resident set can be reported
    // (decode streams the resident set, not the file, when a model is partly
    // offloaded).
    [[maybe_unused]] size_t freeBeforeLoad = 0;
    size_t totalDev = 0;
#ifdef USE_CUDA
    if (dev.have) (void) cudaMemGetInfo(&freeBeforeLoad, &totalDev);
#endif

    size_t threads = opt.threads > 0
                             ? static_cast<size_t>(opt.threads)
                             : tinycoder::ThreadPool::recommendedThreadCount();
    tinycoder::ThreadPool::instance().initialize(threads);

    std::fprintf(stderr, "Loading model: %s\n", opt.modelPath.c_str());
    tinycoder::Model model;
    std::string err;
    // The window has to be requested before load: it sizes the caches.
    if (opt.ctx > 0 && !model.setContextLength(opt.ctx)) {
        std::fprintf(stderr, "FATAL: cannot set context length %u\n", opt.ctx);
        return 1;
    }
    if (!model.load(opt.modelPath, &err)) {
        std::fprintf(stderr, "FATAL: model load failed: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "  %s, %u layers, hidden %u, intermediate %u, vocab %u\n",
                 model.config().modelName.c_str(), model.config().numLayers,
                 model.config().hiddenSize, model.config().intermediateSize,
                 model.config().vocabSize);

    // --gpu is a promise about the numbers that follow.  Upload (and the
    // kernel self-test inside it) before the warmup so a binary with no code
    // for this device fails here instead of after a multi-minute CPU prefill.
#ifdef USE_CUDA
    if (opt.forceGpu == 1) {
        std::string upErr;
        if (!model.gpuUploadIfEnabled(&upErr)) {
            std::fprintf(stderr,
                         "[bench] --gpu was requested but the GPU path could "
                         "not be initialised%s%s\n",
                         upErr.empty() ? "" : ": ", upErr.c_str());
            return 2;
        }
    }
#endif

    std::vector<int32_t> prompt;
    if (!opt.promptIdsPath.empty()) {
        std::ifstream f(opt.promptIdsPath);
        if (!f) {
            std::fprintf(stderr, "FATAL: cannot read prompt file: %s\n",
                         opt.promptIdsPath.c_str());
            return 2;
        }
        int64_t t = 0;
        while (f >> t) {
            if (t < 0 || t >= static_cast<int64_t>(model.config().vocabSize)) {
                std::fprintf(stderr,
                             "FATAL: prompt token %lld outside the model vocab\n",
                             static_cast<long long>(t));
                return 2;
            }
            prompt.push_back(static_cast<int32_t>(t));
        }
        if (prompt.empty()) {
            std::fprintf(stderr, "FATAL: empty prompt file: %s\n",
                         opt.promptIdsPath.c_str());
            return 2;
        }
        opt.nPrompts = static_cast<int32_t>(prompt.size());
    } else if (!opt.promptText.empty()) {
        prompt = model.tokenizer().encode(opt.promptText);
        if (prompt.empty()) {
            std::fprintf(stderr, "FATAL: --prompt-text produced no tokens\n");
            return 2;
        }
        opt.nPrompts = static_cast<int32_t>(prompt.size());
    } else {
        prompt = buildPrompt(opt.nPrompts);
    }
    const int32_t vocab = static_cast<int32_t>(model.config().vocabSize);

    std::fprintf(stderr,
                 "Bench: pp=%d tg=%d reps=%d threads=%zu  (greedy, decode-only "
                 "timing, warmup+reps)\n\n",
                 opt.nPrompts, opt.nGen, opt.reps, threads);

    // ---- Warmup rep ----
    // The warmup is the COLD first-touch pass (page cache miss): on a 35 GB
    // qwen35moe model in <35 GB RAM it is 15-23x slower than the warm reps and
    // matches the COLD numbers the question tests used to report — the exact
    // mismatch ([bench-parity] below reconciles the two harnesses).
    double coldTg = 0.0, coldPp = 0.0;
    bool rowOk = true;
    {
        double prefillMs = 0.0;
        auto r = runOneRep(model, prompt, opt.nGen, prefillMs, vocab, "cold");
        rowOk = r.ok;
        if (r.ok) {
            coldTg = r.tokens / (r.ms / 1000.0);
            coldPp = opt.nPrompts / (prefillMs / 1000.0);
            std::fprintf(stderr,
                         "  warmup (COLD): %d tg tok in %.1f ms (%.1f tg tok/s); "
                         "prefill %d tok in %.1f ms (%.1f pp tok/s)\n",
                         r.tokens, r.ms, coldTg, opt.nPrompts, prefillMs, coldPp);
        } else {
            // The prefill timer ran while the forward was refused: reporting
            // nPrompts/prefillMs here is the 2752 tok/s fake.  Say nothing
            // was timed and fail below, before any row is printed.
            std::fprintf(stderr, "  warmup (COLD): forward refused, nothing timed\n");
        }
    }
    if (!rowOk) {
        std::fprintf(stderr, "[bench] row FAILED: forward refused\n");
        return 1;
    }

    // Which path produced the warmup?  A CUDA build falls back to the CPU on a
    // GPU fault (that is by design), and a benchmark that does not say so
    // reports CPU numbers under a GPU heading.  With --gpu, a fallback is a
    // failed run, not a result.
    {
        const bool gpuActive = model.gpuPathActive();
        std::fprintf(stderr, "[bench] compute path: %s\n",
                     gpuActive ? "GPU" : "CPU");
#ifdef USE_CUDA
        // In a CPU-only build --gpu has already failed at the option check
        // above, so only the CUDA build can reach this promise.
        if (opt.forceGpu == 1 && !gpuActive) {
            std::fprintf(stderr,
                         "[bench] --gpu was requested but the GPU path did not "
                         "complete a forward; refusing to report CPU numbers. "
                         "See the [gpu] diagnostics above.\n");
            return 2;
        }
#endif
    }

    // ---- Measured reps ----
    std::vector<double> tokPerSec;
    std::vector<double> decodeMs;
    std::vector<double> prefillTokPerSec;
    std::vector<double> prefillMsVec;
    for (int r = 0; r < opt.reps; ++r) {
        double prefillMs = 0.0;
        char repLabel[32];
        std::snprintf(repLabel, sizeof(repLabel), "rep %d", r + 1);
        auto res = runOneRep(model, prompt, opt.nGen, prefillMs, vocab, repLabel);
        if (!res.ok) {
            rowOk = false;
            std::fprintf(stderr, "  rep %d: forward refused, nothing timed\n",
                         r + 1);
            continue;
        }
        prefillMsVec.push_back(prefillMs);
        double rate = res.tokens / (res.ms / 1000.0);
        double ppRate = opt.nPrompts / (prefillMs / 1000.0);
        tokPerSec.push_back(rate);
        decodeMs.push_back(res.ms);
        prefillTokPerSec.push_back(ppRate);
        std::fprintf(stderr,
                     "  rep %d: %d tok in %.1f ms (%.1f tg tok/s); prefill %d tok "
                     "in %.1f ms (%.1f pp tok/s)\n",
                     r + 1, res.tokens, res.ms, rate, opt.nPrompts, prefillMs,
                     ppRate);
    }

    if (!rowOk) {
        // One refused rep is enough: the row has no complete forward behind
        // it, and a partial average of the other reps would hide that.
        std::fprintf(stderr, "[bench] row FAILED: forward refused\n");
        return 1;
    }

    // ---- Aggregate (mean ± stdev over reps) ----
    double mean = 0.0;
    for (double v: tokPerSec) mean += v;
    mean /= static_cast<double>(opt.reps);
    double var = 0.0;
    for (double v: tokPerSec) var += (v - mean) * (v - mean);
    var /= static_cast<double>(std::max(1, opt.reps - 1));
    double stdev = std::sqrt(var);

    double meanMs = 0.0;
    for (double v: decodeMs) meanMs += v;
    meanMs /= static_cast<double>(opt.reps);

    double meanPrefillMs = 0.0;
    for (double v: prefillMsVec) meanPrefillMs += v;
    meanPrefillMs /= static_cast<double>(opt.reps);

    double meanPp = 0.0;
    for (double v: prefillTokPerSec) meanPp += v;
    meanPp /= static_cast<double>(prefillTokPerSec.size());
    const double stdevPp = sampleStdev(prefillTokPerSec);
    // One sample has no spread estimate.  Printing 0.0 claims a perfectly
    // repeatable measurement; n/a is the honest value.
    const std::string spreadTg = opt.reps < 2 ? "n/a" : std::to_string(stdev);
    const std::string spreadPp = opt.reps < 2 ? "n/a" : std::to_string(stdevPp);

    std::printf("tg%d | %d threads | %.2f +/- %s tok/s | %.1f ms/decode (mean) || "
                "pp%d | %.1f +/- %s tok/s | %.1f ms (mean)\n",
                opt.nGen, static_cast<int>(threads), mean, spreadTg.c_str(), meanMs,
                opt.nPrompts, meanPp, spreadPp.c_str(), meanPrefillMs);

    // Physics.  Decode compares resident/checkpoint bytes against the card's
    // memory roof; prefill (when --params-b is given) compares the implied
    // TFLOPS against the int8 ceiling.  An impossible decode row is the issue-16
    // signature -- 2 184 tok/s on a 15.7 GB model against a 1.8 TB/s card -- and
    // it must not exit 0.
    int physics = 0;
    {
        uint64_t resident = 0;
#ifdef USE_CUDA
        if (dev.have) {
            size_t freeAfter = freeBeforeLoad;
            size_t t = 0;
            if (cudaMemGetInfo(&freeAfter, &t) == cudaSuccess) {
                totalDev = t;
                if (freeBeforeLoad > freeAfter) {
                    resident = freeBeforeLoad - freeAfter;
                }
            }
        }
#endif
        const uint64_t fileBytes = checkpointBytes(opt.modelPath);
        // A decode step streams the WEIGHTS, and the checkpoint is an upper
        // bound on those.  The device-resident set also holds the KV cache, the
        // prefill fp16 twins and scratch, which decode does not stream -- using
        // it made a 5.6 GB model on an 11 GB card with 2.5 GB of twins report
        // 122% of roof when the weights were at 78%.  Report it, do not charge
        // it.
        const uint64_t bytes = fileBytes > 0 ? fileBytes : resident;
        // Activated bytes per token, when the operator supplies them (MoE).
        const uint64_t checkBytes = opt.activeGB > 0.0
                                            ? static_cast<uint64_t>(opt.activeGB * 1e9)
                                            : bytes;
        std::fprintf(stderr,
                     "[bench] residency: %llu MiB device-resident, %llu MiB on disk "
                     "(checkpoint), %llu MiB device total\n",
                     static_cast<unsigned long long>(resident >> 20),
                     static_cast<unsigned long long>(fileBytes >> 20),
                     static_cast<unsigned long long>(totalDev >> 20));
        if (checkBytes > 0 && dev.roofGbps > 0) {
            const double implied = static_cast<double>(checkBytes) * mean / 1e9;
            physics = std::max(physics, physicsVerdict("decode", implied,
                                                       dev.roofGbps, true));
        }
        if (opt.paramsB > 0.0 && dev.int8Tops > 0 && meanPp > 0.0) {
            const double tflops = 2.0 * opt.paramsB * 1e9 * meanPp / 1e12;
            physics = std::max(physics, physicsVerdict("prefill", tflops,
                                                       dev.int8Tops, false));
        } else if (opt.paramsB <= 0.0) {
            std::fprintf(stderr,
                         "[bench] physics: prefill not checked (pass --params-b <N> "
                         "with the model's parameter count in billions)\n");
        }
    }

    // Bench-parity summary: the two harnesses (this bench and the gtest
    // question tests) intentionally report the SAME quantity — decode-only
    // tg tok/s — with the cache state made explicit.  The question tests
    // warm the page cache once (SharedTestEnv) and emit
    //   [bench-parity] generation N tok @ X tg tok/s (...warm/cold)
    // so bench-warm should match test-warm within measurement noise.
    std::printf(
            "[bench-parity] pp %d tok @ %.2f tok/s (cold warmup) || %.2f +/- %s "
            "tok/s (warm reps) || tg %d tok @ %.2f tok/s (cold warmup) || "
            "%.2f +/- %s tok/s (warm reps)\n",
            opt.nPrompts, coldPp, meanPp, spreadPp.c_str(), opt.nGen, coldTg, mean,
            spreadTg.c_str());

    if (physics >= 2) {
        std::fprintf(stderr,
                     "[bench] FATAL: a number above this card's physical ceiling. "
                     "No kernel did the work; this row is not a result.\n");
        return 3;
    }
    return 0;
}
