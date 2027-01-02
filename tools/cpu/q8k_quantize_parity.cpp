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

// Bit-exactness gate for the vectorised quantizeQ8K against a verbatim copy of the
// scalar reference, over adversarial data (exact .5 ties, zeros, denormals, both
// signs, and the first-max-with-duplicate case).
#include "GGMLDequantize.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using tinycoder::Q8KBlock;
static void scalarRef(const float *x, uint32_t n, Q8KBlock *out) {
    const uint32_t nb = n / 256;
    for (uint32_t b = 0; b < nb; ++b) {
        const float *xb = x + (size_t) b * 256;
        Q8KBlock &blk = out[b];
        float max = 0.0f, amax = 0.0f;
        for (uint32_t j = 0; j < 256; ++j) {
            float ax = std::fabs(xb[j]);
            if (ax > amax) {
                amax = ax;
                max = xb[j];
            }
        }
        if (amax <= 0.0f) {
            blk.d = 0.0f;
            std::memset(blk.qs, 0, 256);
            std::memset(blk.bsums, 0, sizeof(blk.bsums));
            continue;
        }
        const float iscale = -127.0f / max;
        for (uint32_t j = 0; j < 256; ++j) {
            int v = static_cast<int>(std::round(iscale * xb[j]));
            blk.qs[j] = static_cast<int8_t>(std::min(127, v));
        }
        for (uint32_t j = 0; j < 16; ++j) {
            int sum = 0;
            for (uint32_t ii = 0; ii < 16; ++ii) sum += blk.qs[j * 16 + ii];
            blk.bsums[j] = static_cast<int16_t>(sum);
        }
        blk.d = 1.0f / iscale;
    }
}
int main(int argc, char **argv) {
    if (tinycoder::handleVersionOption(argc, argv)) return 0;
    // Fixed seed: this parity probe must be reproducible, not random.
    std::mt19937 rng(12345);//-V1057
    std::vector<float> cases;
    // 1: random gaussian, 2: exact .5 ties, 3: negatives-dominant, 4: zeros,
    // 5: duplicate maxima, 6: denormal-scale magnitudes
    std::normal_distribution<float> g(0.f, 1.f);
    for (int i = 0; i < 256 * 64; ++i) cases.push_back(g(rng));
    for (int i = 0; i < 256 * 16; ++i) cases.push_back((i % 2) ? 0.5f : -0.5f);
    for (int i = 0; i < 256 * 16; ++i) cases.push_back(-std::fabs(g(rng)));
    for (int i = 0; i < 256 * 16; ++i) cases.push_back(0.0f);
    for (int i = 0; i < 256 * 16; ++i) cases.push_back((i % 7 == 0) ? 3.0f : (i % 7 == 1 ? -3.0f : g(rng)));
    for (int i = 0; i < 256 * 16; ++i) cases.push_back(g(rng) * 1e-6f);
    const uint32_t n = (uint32_t) cases.size();
    std::vector<Q8KBlock> a(n / 256), b(n / 256);
    scalarRef(cases.data(), n, a.data());
    tinycoder::GGMLDequantize::quantizeQ8K(cases.data(), n, b.data());
    long bad = 0;
    for (uint32_t i = 0; i < n / 256; ++i) {
        if (std::memcmp(a[i].qs, b[i].qs, 256) != 0) ++bad;
        else if (std::memcmp(a[i].bsums, b[i].bsums, sizeof(a[i].bsums)) != 0)
            ++bad;
        else if (std::memcmp(&a[i].d, &b[i].d, sizeof(float)) != 0)
            ++bad;
    }
    std::printf("blocks=%u mismatched=%ld\n", n / 256, bad);
    return bad == 0 ? 0 : 1;
}
