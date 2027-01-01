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

// GpuSelfTest.hpp -- launch one real kernel before any weights are uploaded.
//
// The self-test is the difference between "CUDA initialized" and "this binary
// can execute a kernel on this device".  cudaGetDeviceProperties() succeeds on
// a Blackwell card even when the build carries only sm_75/80/86 code and the
// driver refuses to JIT it; the first real launch is where that shows up.  With
// device linking (-rdc=true) every kernel in the engine lives in one module, so
// one launch exercises the same JIT/arch decision every later launch will make.
//
// On failure the returned message names the device, the driver/runtime CUDA
// versions, the architectures this binary was built for, and the two ways out
// (rebuild for the device, or match the toolkit to the driver -- the WSL case).

#pragma once

#include <string>

namespace tinycoder::gpu {

    // Returns true when a kernel launched and produced the expected value.
    // On failure fills `err` with a multi-line diagnostic (already prefixed with
    // "[gpu] "), safe to print and to return as an upload error.
    bool gpuKernelSelfTest(std::string &err);

}// namespace tinycoder::gpu
