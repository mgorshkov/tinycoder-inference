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

#include <cstdio>
#include <cstring>

// The CMake project version (project(... VERSION ...) in CMakeLists.txt).
// CMakeLists.txt defines TINYCODER_VERSION for every target in the build, so
// every tool -- and the standalone probes that do not link tinycoder_core --
// prints the same value the library was built with.
#ifndef TINYCODER_VERSION
#define TINYCODER_VERSION "unknown"
#endif

namespace tinycoder {

    /// The CMake project version compiled into this binary.
    inline const char *version() { return TINYCODER_VERSION; }

    /// The shared `--version` option: prints "<tool> <version>" and returns true,
    /// so a tool's main can exit before its own parser runs or a model is loaded.
    inline bool handleVersionOption(int argc, char **argv) {
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--version") != 0) continue;
            const char *name =
                    (argc > 0 && argv[0] != nullptr) ? argv[0] : "tinycoder";
            const char *slash = std::strrchr(name, '/');
            if (slash != nullptr) name = slash + 1;
            std::printf("%s %s\n", name, version());
            return true;
        }
        return false;
    }

}// namespace tinycoder
