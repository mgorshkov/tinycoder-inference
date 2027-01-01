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

// Reconstruction of a non-fused linear into host memory.
#pragma once

bool ensureReconstructed(Linear &lin, std::string &err) {
    if (lin.d.reconstructed) return true;
    const uint32_t k = lin.d.k, n = lin.d.n;
    const uint32_t tilesK = k / 16u;
    const uint32_t tilesN = n / 16u;
    if (lin.d.frac) {
        decodeTilesFrac<<<tilesK * tilesN, 256, 0, stream()>>>(
                static_cast<const uint16_t *>(lin.d.packed), lin.d.bitrate10 / 10u,
                tilesN, lin.d.tileU16, lin.d.scratch, n);
    } else if (lin.d.bitrate10 / 10u <= 3u) {
        decodeTilesIntNative<<<tilesK * tilesN, 32, 0, stream()>>>(
                static_cast<const uint16_t *>(lin.d.packed), lin.d.bitrate10 / 10u,
                lin.d.codebook, tilesN, lin.d.tileU16, lin.d.scratch, n);
    } else {
        decodeTilesInt<<<tilesK * tilesN, 256, 0, stream()>>>(
                static_cast<const uint16_t *>(lin.d.packed), lin.d.bitrate10 / 10u,
                lin.d.codebook, tilesN, lin.d.tileU16, lin.d.scratch, n);
    }
    // leftH128 covers 8 columns per block, so grid.y must span n/8;
    // launching tilesK blocks only transformed the first 8 columns and
    // made reconstruct() disagree with the CPU codec (matrix parity
    // 6.5-99.7 in tools/exl3_gpu_parity).
    leftH128<<<dim3(tilesK, (n + 7u) / 8u), 128, 0, stream()>>>(
            lin.d.suh, lin.d.scratch, k, n);
    rightH128<<<dim3(k, (n + 127u) / 128u), 128, 0, stream()>>>(
            lin.d.svh, lin.d.scratch, k, n);
    dim3 tblock(32, 32);
    // Grid.x covers the k (in-row) axis, grid.y the n (in-col) axis,
    // matching the swapped-role indexing inside transposeKN.
    dim3 tgrid((k + 31u) / 32u, (n + 31u) / 32u);
    transposeKN<<<tgrid, tblock, 0, stream()>>>(lin.d.scratch, lin.wT, k, n);
    cudaError_t e = cudaStreamSynchronize(stream());
    if (e != cudaSuccess) {
        err = std::string("EXL3 reconstruct: ") + cudaGetErrorString(e);
        return false;
    }
    lin.d.reconstructed = true;
    return true;
}
