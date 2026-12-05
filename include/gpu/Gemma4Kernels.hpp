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

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

// The device kernels are only visible to nvcc; host translation units (the unit
// tests, the stub build) see the launcher declarations alone.
#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

// Device kernels for the gemma4 token path.
//
// The forward normalises each branch's OUTPUT and then adds it to the residual
// (pre-norm on the hidden feeds the projections, a second norm on the branch
// output feeds the add).  That placement is why these are separate kernels rather
// than the residual-fused form the other architectures use, and it has to be
// followed exactly: normalising the wrong side of the add changes every logit.
namespace tinycoder::gemma4gpu {

#if defined(__CUDACC__)

    /// Emit one 32-value Q8_1 block (36 bytes: half d, half s, 32 int8) from the
    /// value this lane holds.  The GEMV kernels read this layout directly.
    __device__ __forceinline__ void kG4EmitQ81(float v, uint8_t *blk, uint32_t lane) {
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = amax / 127.0f;
        reinterpret_cast<int8_t *>(blk + 4)[lane] =
                (amax == 0.0f) ? static_cast<int8_t>(0)
                               : static_cast<int8_t>(roundf(v / d));
        if (lane == 0u) {
            __half *ds = reinterpret_cast<__half *>(blk);
            ds[0] = __float2half(d);
            ds[1] = __float2half(sum);
        }
    }

    /// y = rmsNorm(x, w) and q81 = Q8_1(y).  One block, shared staging, so any n
    /// that fits shared memory works (hidden is 2560 here, which the deepseek2
    /// twin's two-iteration emission cannot cover).
    __global__ void kG4NormQ81(const float *__restrict__ x, const float *__restrict__ w,
                               float *__restrict__ y, uint8_t *__restrict__ q81,
                               uint32_t n, float eps) {
        extern __shared__ float sh[];
        float acc = 0.0f;
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = x[i];
            acc = fmaf(v, v, acc);
        }
        sh[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
            if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
            __syncthreads();
        }
        const float rms = rsqrtf(sh[0] / static_cast<float>(n) + eps);
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = x[i] * rms * w[i];
            y[i] = v;
            sh[i] = v;
        }
        __syncthreads();
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t warps = blockDim.x >> 5u;
        const uint32_t blocks = n / 32u;
        for (uint32_t b = warp; b < blocks; b += warps)
            kG4EmitQ81(sh[b * 32u + lane], q81 + static_cast<size_t>(b) * 36u, lane);
    }

    /// residual += rmsNorm(branch, w).
    __global__ void kG4PostNormAdd(float *__restrict__ residual,
                                   const float *__restrict__ branch,
                                   const float *__restrict__ w, uint32_t n, float eps) {
        extern __shared__ float sh[];
        float acc = 0.0f;
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = branch[i];
            acc = fmaf(v, v, acc);
        }
        sh[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
            if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
            __syncthreads();
        }
        const float rms = rsqrtf(sh[0] / static_cast<float>(n) + eps);
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
            residual[i] += branch[i] * rms * w[i];
    }

    /// gate = gelu(gate) * up, tanh form.
    __global__ void kG4GeluMul(float *__restrict__ gate, const float *__restrict__ up,
                               uint32_t n) {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        const float v = gate[i];
        const float g = 0.5f * v *
                        (1.0f + tanhf(0.7978845608028654f *
                                      (v + 0.044715f * v * v * v)));
        gate[i] = g * up[i];
    }

    /// dstPe[l * nEmbd + i] = rms(modelProj slice) * projNorm[i] / sqrt(2)
    ///                      + tokenRow[l * nEmbd + i] * sqrt(nEmbd) / sqrt(2)
    /// One block per layer slice.
    __global__ void kG4PleCombine(float *__restrict__ dstPe,
                                  const float *__restrict__ modelProj,
                                  const float *__restrict__ tokenRow,
                                  const float *__restrict__ projNorm, uint32_t nEmbd,
                                  float eps) {
        extern __shared__ float sh[];
        const uint32_t l = blockIdx.x;
        const float *src = modelProj + static_cast<size_t>(l) * nEmbd;
        float acc = 0.0f;
        for (uint32_t i = threadIdx.x; i < nEmbd; i += blockDim.x) {
            const float v = src[i];
            acc = fmaf(v, v, acc);
        }
        sh[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
            if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
            __syncthreads();
        }
        const float rms = rsqrtf(sh[0] / static_cast<float>(nEmbd) + eps);
        const float projScale = 0.70710678f;// 1/sqrt(2)
        const float tokScale = sqrtf(static_cast<float>(nEmbd)) * projScale;
        float *dst = dstPe + static_cast<size_t>(l) * nEmbd;
        const float *tok = tokenRow + static_cast<size_t>(l) * nEmbd;
        for (uint32_t i = threadIdx.x; i < nEmbd; i += blockDim.x)
            dst[i] = src[i] * rms * projNorm[i] * projScale + tok[i] * tokScale;
    }

#endif// __CUDACC__

    // ---- host launchers (defined in cuda/gemma4/Gemma4Gpu.cu) ----
    bool launchNormQ81(const float *x, const float *w, float *y, uint8_t *q81,
                       uint32_t n, float eps, cudaStream_t st);
    bool launchPostNormAdd(float *residual, const float *branch, const float *w,
                           uint32_t n, float eps, cudaStream_t st);
    bool launchGeluMul(float *gate, const float *up, uint32_t n, cudaStream_t st);
    bool launchPleCombine(float *dstPe, const float *modelProj, const float *tokenRow,
                          const float *projNorm, uint32_t nLayers, uint32_t nEmbd,
                          float eps, cudaStream_t st);

}// namespace tinycoder::gemma4gpu
