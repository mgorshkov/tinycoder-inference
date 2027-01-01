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

// Materialise-path helpers and the non-fused linear module state.
#pragma once

// ---- 128-wide normalized Hadamard (shared-memory FWHT) ----
// 128 threads cooperate on one 128-vector staged in shared memory.
//
// Implemented as a statically-unrolled ping-pong between two shared
// buffers (A -> B -> A ...).  Each butterfly stage reads one buffer and
// writes the other with a single barrier in between, so every read is
// guaranteed to precede every write without the read/write aliasing a
// single in-place buffer would create.  The double buffer must use
// STATIC (fully unrolled) indices: an in-place or dynamically-indexed
// variant makes NVRTC ptxas (CUDA 12.4, sm_75/80/86) fail with
// "Register allocation failed with register count of '7'", so the
// alternation is written out literally.
__device__ __forceinline__ void fwht128Smem(float *s) {
    __shared__ float A[128];
    __shared__ float B[128];
    const uint32_t i = threadIdx.x;
    A[i] = s[i];
    __syncthreads();
#define EXL3_FWHT_STAGE(src, dst, L)            \
    do {                                        \
        const float a = src[i];                 \
        const float b = src[i ^ (L)];           \
        dst[i] = (i & (L)) ? (b - a) : (a + b); \
    } while (0)
    EXL3_FWHT_STAGE(A, B, 1u);
    __syncthreads();
    EXL3_FWHT_STAGE(B, A, 2u);
    __syncthreads();
    EXL3_FWHT_STAGE(A, B, 4u);
    __syncthreads();
    EXL3_FWHT_STAGE(B, A, 8u);
    __syncthreads();
    EXL3_FWHT_STAGE(A, B, 16u);
    __syncthreads();
    EXL3_FWHT_STAGE(B, A, 32u);
    __syncthreads();
    EXL3_FWHT_STAGE(A, B, 64u);
    __syncthreads();
    s[i] = B[i];
#undef EXL3_FWHT_STAGE
}

// Left Hadamard over k (128-wide row bands), per column, times suh.
// Grid: one block per k-band.  128 threads.
__global__ void leftH128(const float *__restrict__ suh, float *__restrict__ recon,
                         uint32_t k, uint32_t n) {
    const uint32_t kb = blockIdx.x * 128u;
    if (kb >= k) return;
    __shared__ float s[128];
    const float scale = rsqrtf(128.0f);
    // blockIdx.y splits the n columns: the original looped over all n
    // serially inside k/128 blocks, which left the GPU 99% idle and
    // dominated EXL3 prefill (5 ms per matrix).
    const uint32_t c0 = blockIdx.y * 8u;
    const uint32_t c1 = (c0 + 8u) < n ? (c0 + 8u) : n;
    for (uint32_t c = c0; c < c1; ++c) {
        s[threadIdx.x] = recon[static_cast<size_t>(kb + threadIdx.x) * n + c];
        __syncthreads();
        fwht128Smem(s);
        const float sign = suh ? suh[kb + threadIdx.x] : 1.0f;
        recon[static_cast<size_t>(kb + threadIdx.x) * n + c] =
                s[threadIdx.x] * scale * sign;
        __syncthreads();
    }
}

// Right Hadamard over n (128-wide column bands), per row, times svh.
// Grid: one block per row.  128 threads.
__global__ void rightH128(const float *__restrict__ svh, float *__restrict__ recon,
                          uint32_t k, uint32_t n) {
    const uint32_t r = blockIdx.x;
    if (r >= k) return;
    __shared__ float s[128];
    const float scale = rsqrtf(128.0f);
    float *row = recon + static_cast<size_t>(r) * n;
    // blockIdx.y splits the 128-wide n bands across blocks.
    const uint32_t nb0 = blockIdx.y * 128u;
    const uint32_t nb1 = (nb0 + 128u) < n ? (nb0 + 128u) : n;
    for (uint32_t nb = nb0; nb < nb1; nb += 128u) {
        s[threadIdx.x] = row[nb + threadIdx.x];
        __syncthreads();
        fwht128Smem(s);
        const float sign = svh ? svh[nb + threadIdx.x] : 1.0f;
        row[nb + threadIdx.x] = s[threadIdx.x] * scale * sign;
        __syncthreads();
    }
}

// [k][n] row-major -> [n][k] row-major transpose (tiled, canonical form).
// Block (bx, by) reads in-tile rows bx*32.., cols by*32.. and writes the
// transposed tile; out[n][k] holds out[col][row] = in[row][col].
// Grid must be dim3(ceil(k/32), ceil(n/32)).
__global__ void transposeKN(const float *__restrict__ in, float *__restrict__ out,
                            uint32_t k, uint32_t n) {
    __shared__ float t[32][33];
    const uint32_t inRow = blockIdx.x * 32u + threadIdx.y;
    const uint32_t inCol = blockIdx.y * 32u + threadIdx.x;
    if (inRow < k && inCol < n) {
        t[threadIdx.y][threadIdx.x] = in[static_cast<size_t>(inRow) * n + inCol];
    }
    __syncthreads();
    const uint32_t outRow = blockIdx.y * 32u + threadIdx.x;// = in col
    const uint32_t outCol = blockIdx.x * 32u + threadIdx.y;// = in row
    if (outRow < n && outCol < k) {
        out[static_cast<size_t>(outRow) * k + outCol] = t[threadIdx.y][threadIdx.x];
    }
}

// y[o] = dot(x, WT[o][0..k)) ; WT is [n][k] row-major.
__global__ void gemvF32(const float *__restrict__ x, const float *__restrict__ wt,
                        float *__restrict__ out, uint32_t n, uint32_t k) {
    const uint32_t o = blockIdx.x;
    if (o >= n) return;
    const float *wRow = wt + static_cast<size_t>(o) * k;
    float acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < k; i += blockDim.x) {
        acc = fmaf(x[i], wRow[i], acc);
    }
    for (uint32_t off = 16; off; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    __shared__ float srow[8];
    if ((threadIdx.x & 31u) == 0u) srow[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (uint32_t w = 0; w < blockDim.x / 32u; ++w) s += srow[w];
        out[o] = s;
    }
}

// Expand a packed ±1 bitfield into floats: set bit -> -1, clear -> +1;
// bit i of word (e/16) maps to element e (mirrors expandPackedSigns).
__global__ void expandSigns(const uint16_t *__restrict__ packed,
                            float *__restrict__ out, uint32_t count) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= count) return;
    const uint16_t bits = packed[e >> 4];
    const uint32_t bit = e & 15u;
    out[e] = ((bits >> bit) & 1u) ? -1.0f : 1.0f;
}

// ---- Module state ----
struct Linear {
    Exl3DeviceLinear d;
    float *wT = nullptr;// transposed [n][k]
};
std::unordered_map<int64_t, Linear> g_linears;
std::mutex g_mutex;
int64_t g_nextHandle = 1;

template<typename T>
bool deviceAlloc(T **p, size_t bytes, std::string &err) {
    if (bytes == 0) {
        *p = nullptr;
        return true;
    }
    cudaError_t e = cudaMalloc(reinterpret_cast<void **>(p), bytes);
    if (e != cudaSuccess) {
        err = std::string("cudaMalloc: ") + cudaGetErrorString(e);
        *p = nullptr;
        return false;
    }
    return true;
}

bool ensureReconstructed(Linear &lin, std::string &err);
