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

// ArchPolicyTest.cpp — the per-architecture facts and routing decisions.
//
// The engine has one card it is measured on (RTX 2080 Ti, sm_75), one it was
// tuned on (RTX 3090, sm_86) and one borrowed board (Orin Nano, sm_87).  Every
// other card -- A100, L40S, H100, B200, B300, Rubin -- is supported by
// construction, so the construction is what these tests pin: the documented
// per-cc limits, and the routing answers a card gets from its compute
// capability alone.  A failure here means a datacenter card would silently
// inherit a decision nobody made for it.
//
// The status-quo expectations are deliberately "today's answer", not "the
// right answer": isAmpere() was `major == 8` and int8GemmTwinSkipArch() was
// `cc in [800, 900)`, which is reproduced here exactly so this refactor cannot
// move a measured card.

#include <gtest/gtest.h>

#include <cstdlib>
#include <string>

#include "gpu/GpuCaps.hpp"
#ifdef USE_CUDA
#include "Int8Gemm.hpp"
#endif

using tinycoder::gpu::ArchPolicy;
using tinycoder::gpu::archPolicyForCc;
using tinycoder::gpu::GpuCaps;
using tinycoder::gpu::gpuCaps;
using tinycoder::gpu::gpuCapsForCc;
using tinycoder::gpu::resetGpuCapsForTest;
using tinycoder::gpu::supportsCpAsync;
using tinycoder::gpu::supportsFp16M16N8K16;
using tinycoder::gpu::supportsInt8Mma;
using tinycoder::gpu::tcArchMinToolkit;

namespace {
    // Every compute capability the engine is expected to meet: T4 through the
    // datacenter Blackwells and DGX Spark.  sm_107 is Rubin and sm_110 is
    // Thor/GB10-class; both are listed even though the toolkit on the reference
    // box (13.2) cannot target 107, because the table is the source of truth
    // for what the build should ask nvcc for once a newer toolkit is present.
    constexpr int kArchs[] = {700, 750, 800, 860, 870, 890, 900,
                              1000, 1030, 1070, 1100, 1200, 1210};
}// namespace

TEST(GpuArchPolicyTest, StaticLimitsMatchTheDocumentedTable) {
    // CUDA programming guide, "Technical Specifications per Compute
    // Capability": the opt-in per-block shared memory and the per-SM figures
    // are what every occupancy decision in this tree is derived from.
    EXPECT_EQ(gpuCapsForCc(750).smemOptinPerBlock, 64 * 1024);
    EXPECT_EQ(gpuCapsForCc(750).smemPerSm, 64 * 1024);
    EXPECT_EQ(gpuCapsForCc(750).threadsPerSm, 1024);

    // A100 is 163 KB per block, not the 99 KB sm_86 shares with Ada: the audit
    // used to model it as 100 KB/SM and 48 warps.
    EXPECT_EQ(gpuCapsForCc(800).smemOptinPerBlock, 163 * 1024);
    EXPECT_EQ(gpuCapsForCc(800).smemPerSm, 164 * 1024);
    EXPECT_EQ(gpuCapsForCc(800).threadsPerSm, 2048);

    EXPECT_EQ(gpuCapsForCc(860).smemOptinPerBlock, 99 * 1024);
    EXPECT_EQ(gpuCapsForCc(860).threadsPerSm, 1536);
    EXPECT_EQ(gpuCapsForCc(890).smemOptinPerBlock, 99 * 1024);
    EXPECT_EQ(gpuCapsForCc(890).threadsPerSm, 1536);

    // Hopper and the datacenter Blackwells share the 227/228 KB geometry.
    for (int cc: {900, 1000, 1030}) {
        EXPECT_EQ(gpuCapsForCc(cc).smemOptinPerBlock, 227 * 1024) << cc;
        EXPECT_EQ(gpuCapsForCc(cc).smemPerSm, 228 * 1024) << cc;
        EXPECT_EQ(gpuCapsForCc(cc).warpsPerSm, 64) << cc;
        EXPECT_EQ(gpuCapsForCc(cc).threadsPerSm, 2048) << cc;
    }

    // Rubin grows shared memory again (328 KB per SM).
    EXPECT_EQ(gpuCapsForCc(1070).smemOptinPerBlock, 327 * 1024);
    EXPECT_EQ(gpuCapsForCc(1070).smemPerSm, 328 * 1024);

    // Blackwell consumer / GB10 stay at the Ada geometry.
    for (int cc: {1200, 1210}) {
        EXPECT_EQ(gpuCapsForCc(cc).smemOptinPerBlock, 99 * 1024) << cc;
        EXPECT_EQ(gpuCapsForCc(cc).warpsPerSm, 48) << cc;
    }
}

TEST(GpuArchPolicyTest, PolicyReproducesTodaysAnswersOnMeasuredCards) {
    // isAmpere() was `major == 8`, so Ada (8.9) answered true as well; that is
    // the behaviour being preserved, not a claim about Ada.
    for (int cc: {750, 800, 860, 870, 890}) {
        const ArchPolicy p = archPolicyForCc(cc);
        const bool ampere = (cc / 100) == 8;// Ampere: [800, 900)
        EXPECT_EQ(p.iqQuantInt8, ampere) << cc;
        EXPECT_EQ(p.twinSkip, ampere) << cc; // int8GemmTwinSkipArch(): [800, 900)
        EXPECT_EQ(p.iq2xsInt8, ampere) << cc;// iq2xsInt8Enabled(): isAmpere()
        EXPECT_EQ(p.sm86ShapeTable, cc == 860) << cc;
    }
}

TEST(GpuArchPolicyTest, UnmeasuredDatacenterPartsKeepTheStatusQuo) {
    // Hopper, the datacenter Blackwells, Rubin and consumer Blackwell all
    // answered false to every one of these before this table existed.  They
    // stay false until a receipt measures otherwise: a predicate widened
    // "because it should be the same" is how the sm_86 twin skip cost sm_75
    // 5% of prefill.
    for (int cc: {900, 1000, 1030, 1070, 1100, 1200, 1210}) {
        const ArchPolicy p = archPolicyForCc(cc);
        EXPECT_FALSE(p.iqQuantInt8) << cc;
        EXPECT_FALSE(p.twinSkip) << cc;
        EXPECT_FALSE(p.iq2xsInt8) << cc;
        EXPECT_FALSE(p.sm86ShapeTable) << cc;
    }
}

TEST(GpuArchPolicyTest, RoofAndCeilingAreTheFastestCardOnThatComputeCapability) {
    // The bench and the receipt check a number against these, so they are the
    // card facts a wrong value turns into a false "impossible" or a false pass.
    // An arch with several cards takes the FASTEST one: the check is a ceiling.
    EXPECT_EQ(tinycoder::gpu::archMemoryRoofGbps(750), 616); // 2080 Ti beats T4
    EXPECT_EQ(tinycoder::gpu::archMemoryRoofGbps(800), 2039);// A100 80 GB SXM
    EXPECT_EQ(tinycoder::gpu::archMemoryRoofGbps(860), 936); // 3090 beats A10/A40
    EXPECT_EQ(tinycoder::gpu::archMemoryRoofGbps(890), 1008);// 4090 beats L40S
    EXPECT_EQ(tinycoder::gpu::archMemoryRoofGbps(900), 4800);// H200 beats H100 SXM
    EXPECT_EQ(tinycoder::gpu::archMemoryRoofGbps(1000), 8000);
    EXPECT_EQ(tinycoder::gpu::archMemoryRoofGbps(1030), 8000);
    EXPECT_EQ(tinycoder::gpu::archMemoryRoofGbps(1070), 19200);
    EXPECT_EQ(tinycoder::gpu::archMemoryRoofGbps(1200), 1792);
    EXPECT_EQ(tinycoder::gpu::archMemoryRoofGbps(1210), 273);

    EXPECT_EQ(tinycoder::gpu::archInt8Tops(750), 215);
    EXPECT_EQ(tinycoder::gpu::archInt8Tops(800), 624);
    EXPECT_EQ(tinycoder::gpu::archInt8Tops(860), 300);// A40, not the 3090's 142
    EXPECT_EQ(tinycoder::gpu::archInt8Tops(890), 733);
    EXPECT_EQ(tinycoder::gpu::archInt8Tops(900), 1979);
    EXPECT_EQ(tinycoder::gpu::archInt8Tops(1000), 4500);
    // No published dense figure: 0 means "skip the check", never "zero TOPS".
    EXPECT_EQ(tinycoder::gpu::archInt8Tops(1030), 0);
    EXPECT_EQ(tinycoder::gpu::archInt8Tops(1070), 0);
}

TEST(GpuArchPolicyTest, TheDeviceNameBeatsTheComputeCapability) {
    // sm_75 is the 2080 Ti (616 GB/s) and the T4 (320); sm_80 is an A100 40 GB
    // (1 555), an A100 80 GB (2 039) and an A30 (933). A check that cannot tell
    // them apart certifies a T4 against 616 and a 40 GB A100 against 2 039.
    using tinycoder::gpu::memoryRoofGbpsForName;
    EXPECT_EQ(memoryRoofGbpsForName("NVIDIA GeForce RTX 2080 Ti", 750), 616);
    EXPECT_EQ(memoryRoofGbpsForName("Tesla T4", 750), 320);
    EXPECT_EQ(memoryRoofGbpsForName("NVIDIA A100-SXM4-80GB", 800), 2039);
    EXPECT_EQ(memoryRoofGbpsForName("NVIDIA A100-PCIE-40GB", 800), 1555);
    EXPECT_EQ(memoryRoofGbpsForName("NVIDIA A30", 800), 933);
    EXPECT_EQ(memoryRoofGbpsForName("NVIDIA L4", 890), 300);
    EXPECT_EQ(memoryRoofGbpsForName("NVIDIA L40S", 890), 864);
    EXPECT_EQ(memoryRoofGbpsForName("NVIDIA H200", 900), 4800);
    // Two cards whose compute capability is shared with a much faster part:
    // sm_120 also contains the RTX PRO 6000 (1792 GB/s), sm_89 the RTX 4090
    // (1008 GB/s).  Using the arch ceiling for them inflated the physics check.
    EXPECT_EQ(memoryRoofGbpsForName("NVIDIA RTX PRO 4500 Blackwell", 1200), 896);
    EXPECT_EQ(memoryRoofGbpsForName("NVIDIA GeForce RTX 4080 SUPER", 890), 736);
    EXPECT_EQ(memoryRoofGbpsForName("NVIDIA B300", 1030), 8000);
    EXPECT_EQ(memoryRoofGbpsForName("NVIDIA GB200", 1000), 8000);
    // A name nobody knows falls back to the arch ceiling, never to zero.
    EXPECT_EQ(memoryRoofGbpsForName("NVIDIA Something 9000", 900), 4800);
}

TEST(GpuArchPolicyTest, UnknownInt8CeilingIsReportedAsUnknown) {
    // 0 is archInt8Tops' "no published figure" sentinel.  Printing "0 TOPS"
    // reads like a measured zero and invites someone to compare against it.
    char buffer[32] = {};
    EXPECT_STREQ(tinycoder::gpu::int8TopsLabel(0, buffer, sizeof(buffer)), "unknown");
    EXPECT_STREQ(tinycoder::gpu::int8TopsLabel(4500, buffer, sizeof(buffer)), "4500 TOPS");
}

TEST(GpuArchPolicyTest, NoPolicyEnablesAPathTheArchitectureCannotAssemble) {
    // PTX ISA target notes: mma.m8n8k16.s8 needs sm_75, m16n8k16.f16 and
    // cp.async need sm_80.  A policy that enabled one of these below its floor
    // would be a ptxas error on that target, or NO_DEVICE_CODE at run time.
    for (int cc: kArchs) {
        EXPECT_EQ(supportsInt8Mma(cc), cc >= 750) << cc;
        EXPECT_EQ(supportsFp16M16N8K16(cc), cc >= 800) << cc;
        EXPECT_EQ(supportsCpAsync(cc), cc >= 800) << cc;
        if (archPolicyForCc(cc).iqQuantInt8) {
            EXPECT_TRUE(supportsInt8Mma(cc))
                    << cc << " routes i-quants to int8 without mma.s8";
        }
    }
}

TEST(GpuArchPolicyTest, UnknownArchFallsBackToTheNearestLowerEntry) {
    // A future part (say cc 1040) must not read as "no shared memory at all".
    EXPECT_EQ(gpuCapsForCc(1040).smemOptinPerBlock, gpuCapsForCc(1030).smemOptinPerBlock);
    EXPECT_EQ(gpuCapsForCc(1040).cc, 1040);
    EXPECT_FALSE(gpuCapsForCc(1040).valid);
}

TEST(GpuArchPolicyTest, MinToolkitTableMatchesTheDocumentedFirsts) {
    // First toolkit that could target each architecture, from the CUDA
    // release notes; this is what the build warning and the self-test advice
    // quote, so a wrong entry sends a tester to the wrong toolkit.
    EXPECT_EQ(std::string(tcArchMinToolkit(750)), "10.0");
    EXPECT_EQ(std::string(tcArchMinToolkit(800)), "11.0");
    EXPECT_EQ(std::string(tcArchMinToolkit(860)), "11.1");
    EXPECT_EQ(std::string(tcArchMinToolkit(890)), "11.8");
    EXPECT_EQ(std::string(tcArchMinToolkit(900)), "11.8");
    EXPECT_EQ(std::string(tcArchMinToolkit(1000)), "12.8");
    EXPECT_EQ(std::string(tcArchMinToolkit(1030)), "12.9");
    EXPECT_EQ(std::string(tcArchMinToolkit(1070)), "13.4");
    EXPECT_EQ(std::string(tcArchMinToolkit(1200)), "12.8");
    EXPECT_EQ(std::string(tcArchMinToolkit(1210)), "12.9");
}

#ifdef USE_CUDA
TEST(GpuArchPolicyTest, GemmDispatchAgreesWithThePolicyTableForTheFakeDevice) {
    // The two predicates the uploader and the GEMM both call.  Before this
    // change each answered from its own cudaDeviceGetAttribute, so on a card
    // that is not in the box they could not be tested at all -- and A100
    // (major 8) answered differently from H100 (major 9) for the same question.
    for (int cc: {750, 800, 860, 890, 900, 1000, 1200}) {
        setenv("TINYCODER_FAKE_CC", std::to_string(cc).c_str(), 1);
        resetGpuCapsForTest();
        EXPECT_EQ(tinycoder::gpu::int8GemmTwinSkipArch(),
                  archPolicyForCc(cc).twinSkip)
                << cc;
        EXPECT_EQ(tinycoder::gpu::int8GemmIsSm86(), cc == 860) << cc;
    }
    unsetenv("TINYCODER_FAKE_CC");
    resetGpuCapsForTest();
}
#endif// USE_CUDA

TEST(GpuArchPolicyTest, FakeCcOverridesOnlyTheArchitecture) {
    // Capture this box first: the expectations below are relations against the
    // real device, never literals.  A literal 68 here failed the suite on every
    // A100 (108 SMs) and 3090 (82) -- the cards this work exists for.
    unsetenv("TINYCODER_FAKE_CC");
    resetGpuCapsForTest();
    const GpuCaps real = gpuCaps();

    setenv("TINYCODER_FAKE_CC", "1000", 1);
    resetGpuCapsForTest();
    const GpuCaps c = gpuCaps();
    EXPECT_EQ(c.cc, 1000);
    EXPECT_EQ(c.smemOptinPerBlock, 227 * 1024);
    // Device-derived fields stay real: the SM count, the memory model and the
    // MIG flag are properties of the box, not of the architecture asked about.
    EXPECT_EQ(c.smCount, real.smCount);
    EXPECT_EQ(c.integrated, real.integrated);
    EXPECT_EQ(c.mig, real.mig);

    setenv("TINYCODER_FAKE_CC", "0", 1);
    resetGpuCapsForTest();
    // "0" means "read the device", not "architecture 0".
    EXPECT_EQ(gpuCaps().cc, real.cc);

    // A value with no table row (the build-target spelling "86", not "860") is
    // refused rather than silently read as the P100 row.
    setenv("TINYCODER_FAKE_CC", "86", 1);
    resetGpuCapsForTest();
    EXPECT_EQ(gpuCaps().cc, real.cc) << "86 is not a cc row; it must be ignored";

    unsetenv("TINYCODER_FAKE_CC");
    resetGpuCapsForTest();
    EXPECT_EQ(gpuCaps().cc, real.cc);
}
