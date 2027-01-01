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

#include <cmath>

namespace tinycoder::bench {

    /// @brief Physics verdict for one measurement: 0 ok, 1 above a ceiling,
    ///        2 impossible.
    ///
    /// A non-finite implied value is impossible.  Every comparison against NaN
    /// is false, which is why a -nan decode row once printed "ok": the check
    /// has to reject the value before it compares it with anything.
    inline int benchPhysicsVerdict(double implied, int ceiling, bool hardTwice) {
        if (!std::isfinite(implied)) return 2;
        if (ceiling <= 0) return 0;
        const double limit = hardTwice ? 2.0 * static_cast<double>(ceiling)
                                       : static_cast<double>(ceiling);
        if (implied > limit) return 2;
        if (implied > static_cast<double>(ceiling)) return 1;
        return 0;
    }

}// namespace tinycoder::bench
