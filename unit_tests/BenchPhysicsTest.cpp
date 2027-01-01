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

#include <cmath>

#include <gtest/gtest.h>

#include "../benchmarks/PhysicsCheck.hpp"

// The bench used to print "physics: decode implied -nan ... ok" because every
// comparison against NaN is false.  A non-finite implied value is impossible.
TEST(BenchPhysics, NanIsImpossible) {
    EXPECT_EQ(tinycoder::bench::benchPhysicsVerdict(std::nan(""), 616, false), 2);
}

TEST(BenchPhysics, UnderRoofIsOk) {
    EXPECT_EQ(tinycoder::bench::benchPhysicsVerdict(300.0, 616, false), 0);
}

TEST(BenchPhysics, AboveTwiceIsImpossible) {
    EXPECT_EQ(tinycoder::bench::benchPhysicsVerdict(1300.0, 616, true), 2);
}
