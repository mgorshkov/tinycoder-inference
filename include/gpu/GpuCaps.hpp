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

// GpuCaps.hpp -- one record for "what card is this", and one table for
// "what does this card do differently".
//
// Why this exists: the engine was measured on one card (RTX 2080 Ti, sm_75),
// tuned on a second (RTX 3090, sm_86) and borrowed a third (Orin Nano, sm_87).
// Every other card -- A100, L40S, H100, B200, B300, Rubin -- is supported by
// construction, and before this header the construction was three function-local
// statics called isAmpere()/isSm86()/isAmpere(), each asking the driver its own
// question, plus five more copies in the MoE, FFN, EXL3 and GEMV files.  A card
// therefore got whatever `major == 8` happened to mean; A100 and H100 answered
// differently for IQ2_XS, and nobody chose that.
//
// Two things live here, and only these:
//   1. the documented per-architecture limits (CUDA programming guide,
//      "Technical Specifications per Compute Capability"), as a pure function of
//      the compute capability, so a test can walk the whole matrix on any box;
//   2. the routing policy, keyed by compute capability, whose values are
//      "today's answer" until a receipt measures a card (see
//      docs/superpowers/specs/2026-12-03-datacenter-arch-support-design.md).
//
// Nothing here includes a CUDA header, so a CPU-only build compiles it and the
// policy is unit-tested without a GPU.

#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace tinycoder::gpu {

    /// Static, documented limits of one compute capability.  `valid` is false
    /// when `cc` had no exact entry in the table and the nearest lower one was
    /// used: every caller that prints a budget should print that flag too.
    struct GpuCaps {
        int cc = 0;               ///< 750, 800, 860, 890, 900, 1000, 1030, 1070, 1200, 1210
        int smCount = 0;          ///< from the device (a MIG slice reports its own)
        int smemPerSm = 0;        ///< bytes
        int smemOptinPerBlock = 0;///< bytes; the value cudaFuncSetAttribute may not exceed
        int threadsPerSm = 0;
        int warpsPerSm = 0;
        int blocksPerSmMax = 0; ///< consumer dies 16, datacenter/Volta 32
        bool integrated = false;///< unified memory (Jetson, GH200/GB200 class)
        bool mig = false;       ///< the device name identifies a MIG instance
        bool valid = false;     ///< false = nearest-lower fallback was used
    };

    /// The documented limits for `cc`; no driver call, no allocation.
    /// An unknown `cc` (a future part) gets the nearest lower entry with
    /// `valid == false`, never a zeroed record.
    inline GpuCaps gpuCapsForCc(int cc) noexcept {
        struct Row {
            int cc;
            int smemOptinPerBlock;
            int smemPerSm;
            int threadsPerSm;
            int blocksPerSmMax;
        };
        // Values are the guide's KB figures in bytes.  sm_70/sm_60/sm_61 are the
        // CUDA 12.x table rows; CUDA 13 dropped offline compilation for them but
        // the numbers still describe the hardware a 12.x build targets.
        constexpr Row kRows[] = {
                {600, 64 * 1024, 64 * 1024, 2048, 32},   // P100
                {610, 96 * 1024, 96 * 1024, 2048, 32},   // P40 / P4 / P6
                {700, 96 * 1024, 96 * 1024, 2048, 32},   // V100
                {750, 64 * 1024, 64 * 1024, 1024, 16},   // T4
                {800, 163 * 1024, 164 * 1024, 2048, 32}, // A100 / A800 / A30
                {860, 99 * 1024, 100 * 1024, 1536, 16},  // A10 / A40 / A16 / A2
                {870, 99 * 1024, 100 * 1024, 1536, 16},  // Orin (sm_8x Ampere)
                {890, 99 * 1024, 100 * 1024, 1536, 16},  // L4 / L20 / L40 / L40S
                {900, 227 * 1024, 228 * 1024, 2048, 32}, // H100 / H200 / GH200
                {1000, 227 * 1024, 228 * 1024, 2048, 32},// B100 / B200 / GB200
                {1030, 227 * 1024, 228 * 1024, 2048, 32},// B300 / GB300
                {1070, 327 * 1024, 328 * 1024, 2048, 32},// Rubin
                {1200, 99 * 1024, 100 * 1024, 1536, 16}, // RTX PRO 6000 Blackwell
                {1210, 99 * 1024, 100 * 1024, 1536, 16}, // GB10 / DGX Spark
        };
        constexpr int kCount = static_cast<int>(sizeof(kRows) / sizeof(kRows[0]));

        GpuCaps c;
        c.cc = cc;
        const Row *best = nullptr;
        for (int i = 0; i < kCount; ++i) {
            if (kRows[i].cc == cc) {
                best = &kRows[i];
                c.valid = true;
                break;
            }
            if (kRows[i].cc < cc && (best == nullptr || kRows[i].cc > best->cc)) {
                best = &kRows[i];
            }
        }
        if (best == nullptr) best = &kRows[0];
        c.smemOptinPerBlock = best->smemOptinPerBlock;
        c.smemPerSm = best->smemPerSm;
        c.threadsPerSm = best->threadsPerSm;
        c.warpsPerSm = best->threadsPerSm / 32;
        c.blocksPerSmMax = best->blocksPerSmMax;
        return c;
    }

    /// What one compute capability is allowed to do differently.  Every field is
    /// "the answer this card gave before this table existed" -- the identity of
    /// an accidental behaviour, recorded so it can be changed on purpose.
    struct ArchPolicy {
        bool iqQuantInt8 = false;   ///< i-quants may route to the int8 stream-k GEMM
        bool iq2xsInt8 = false;     ///< IQ2_XS specifically (sm_75 measured a 6% loss)
        bool twinSkip = false;      ///< an int8-routed projection keeps no fp16 twin
        bool sm86ShapeTable = false;///< apply the 3090-measured int8/fp16 shape table
    };

    inline ArchPolicy archPolicyForCc(int cc) noexcept {
        ArchPolicy p;
        // isAmpere() was `major == 8`, which is cc in [800, 900): Ampere
        // proper, Orin, and Ada (8.9) all answered true.  Reproduced exactly,
        // including Ada, so this table cannot move a card that was measured.
        const bool ampere = cc >= 800 && cc < 900;
        p.iqQuantInt8 = ampere;
        p.iq2xsInt8 = ampere;
        p.twinSkip = ampere;
        // The 3090's table (IQ3_XXS +25%, IQ2_S +2.3% at pp512) is a sm_86
        // measurement; sm_87 measured the opposite on its small i-quants and
        // has its own shape list in GemmDispatch.cu.
        p.sm86ShapeTable = cc == 860;
        // sm_90, sm_100, sm_103, sm_107, sm_120, sm_121 keep the status quo
        // above (all false).  When a receipt measures one of them, change it
        // here and add the arch to the unit test that pins it.
        return p;
    }

    /// PTX ISA target notes: mma.m8n8k16.s8 requires sm_75, m16n8k16.f16 and
    /// cp.async require sm_80.  A policy that enabled one of these below its
    /// floor would be a ptxas error on that target.
    constexpr bool supportsInt8Mma(int cc) noexcept { return cc >= 750; }
    constexpr bool supportsFp16M16N8K16(int cc) noexcept { return cc >= 800; }
    constexpr bool supportsCpAsync(int cc) noexcept { return cc >= 800; }

    /// Memory roof (GB/s) for the FASTEST card on this compute capability: a
    /// ceiling a decode number is checked against, never a target.  An arch
    /// shared by several cards takes the fastest, so the check stays sound for
    /// every card on it; `memoryRoofGbpsForName` narrows it by product when the
    /// device name is recognised.
    inline int archMemoryRoofGbps(int cc) noexcept {
        switch (cc) {
            case 600:
                return 732;// P100
            case 610:
                return 346;// P40
            case 700:
                return 900;// V100
            case 750:
                return 616;// 2080 Ti (T4 is 320)
            case 800:
                return 2039;// A100 80 GB SXM (A30 is 933)
            case 860:
                return 936;// 3090 (A10 600, A40 696, A16 200, A2 200)
            case 870:
                return 102;// Orin Nano
            case 890:
                return 1008;// 4090 (L40S/L40 864, L4 300)
            case 900:
                return 4800;// H200 (H100 SXM 3350, H20 4000)
            case 1000:
            case 1030:
                return 8000;// B200 / B300 / GB200 / GB300
            case 1070:
                return 19200;// Rubin
            case 1200:
                return 1792;// RTX PRO 6000 Blackwell
            case 1210:
                return 273;// GB10
            default:
                return 0;// unknown: the caller must say so, not guess
        }
    }

    /// Dense INT8 ceiling (TOPS) for the fastest card on this compute capability.
    /// 0 means "no figure this tree can stand behind": the caller skips the
    /// prefill check rather than dividing by a guess.
    inline int archInt8Tops(int cc) noexcept {
        switch (cc) {
            case 750:
                return 215;// 2080 Ti (T4 is 130)
            case 800:
                return 624;// A100 80 GB
            case 860:
                return 300;// A40 (A10 250, 3090 142)
            case 890:
                return 733;// L40S (4090 660)
            case 900:
                return 1979;// H100 SXM
            case 1000:
                return 4500;// B200 (vendor figure; assumes tcgen05)
            default:
                return 0;
        }
    }

    /// Human-facing label for the dense INT8 ceiling.  A 0 is the sentinel
    /// archInt8Tops returns for "no figure this tree can stand behind"; say
    /// "unknown" rather than "0 TOPS", which reads like a measured zero.
    inline const char *int8TopsLabel(int tops, char *buffer, std::size_t size) noexcept {
        if (tops <= 0) return "unknown";
        std::snprintf(buffer, size, "%d TOPS", tops);
        return buffer;
    }

    /// The memory roof of the product `name` is, when the name is recognised, and
    /// the arch ceiling otherwise.  Product names matter because a compute
    /// capability is a family: sm_80 is a 1 555 GB/s A100 40 GB, a 2 039 GB/s
    /// A100 80 GB and a 933 GB/s A30.
    inline int memoryRoofGbpsForName(const char *name, int cc) noexcept {
        if (name != nullptr) {
            struct Named {
                const char *needle;
                int gbps;
            };
            // Most specific first: "A100" must not swallow "A100 ... 80GB".
            constexpr Named kNames[] = {
                    {"2080 Ti", 616},
                    // Cards whose compute capability also contains a faster
                    // part: the arch ceiling (sm_120 = 1792, sm_89 = 1008)
                    // inflated the physics check for these.
                    {"RTX PRO 4500", 896},
                    {"4080 SUPER", 736},
                    {"T4", 320},
                    {"A100-SXM4-80GB", 2039},
                    {"A100 80GB", 2039},
                    {"A100", 1555},
                    {"A800", 2039},
                    {"A30", 933},
                    {"A10", 600},
                    {"A40", 696},
                    {"L40S", 864},
                    {"L40", 864},
                    {"L20", 864},
                    {"L4", 300},
                    {"H200", 4800},
                    {"H100", 3350},
                    {"H20", 4000},
                    {"H800", 3350},
                    {"GH200", 4800},
                    {"GB300", 8000},
                    {"B300", 8000},
                    {"GB200", 8000},
                    {"B200", 8000},
                    {"B100", 8000},
                    {"V100", 900},
                    {"P100", 732},
                    {"P40", 346},
                    {"P4", 192},
                    {"5975", 1792},
                    {"PRO 6000", 1792},
            };
            for (const Named &n: kNames) {
                if (std::strstr(name, n.needle) != nullptr) return n.gbps;
            }
        }
        return archMemoryRoofGbps(cc);
    }

    /// First CUDA toolkit that could target this compute capability (CUDA
    /// release notes).  Empty when unknown.  Quoted by the build warning and by
    /// the kernel self-test's advice line, so a wrong entry sends a tester to
    /// the wrong toolkit.
    inline const char *tcArchMinToolkit(int cc) noexcept {
        switch (cc) {
            case 600:
            case 610:
                return "8.0";
            case 700:
                return "9.0";
            case 750:
                return "10.0";
            case 800:
                return "11.0";
            case 860:
                return "11.1";
            case 890:
            case 900:
                return "11.8";
            case 1000:
            case 1200:
                return "12.8";
            case 1030:
            case 1210:
                return "12.9";
            case 1070:
                return "13.4";
            case 1100:
                return "13.0";
            default:
                return "";
        }
    }

    /// The device this process is on, filled once.  Device-derived fields
    /// (smCount, integrated, mig) are always real; TINYCODER_FAKE_CC overrides
    /// the compute capability *and* the static limits, so a test can ask "what
    /// would an sm_100 answer" on an sm_75 box.  "0" means "read the device".
    /// A fake cc is announced on stderr, so a benchmark can never describe a
    /// card that is not in the box without saying so.
    const GpuCaps &gpuCaps() noexcept;

    /// Test-only: forget the cached record so the next gpuCaps() re-reads the
    /// environment and the driver.
    void resetGpuCapsForTest() noexcept;

}// namespace tinycoder::gpu
