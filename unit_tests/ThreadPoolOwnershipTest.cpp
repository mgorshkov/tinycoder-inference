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

// Per-model thread pools: a Model owns its pool, binds it on the calling thread
// for the duration of forward(), and each worker resolves current() to its own
// owner. These tests cover the binding contract that the 60+ kernel call sites
// depend on (they call ThreadPool::current() instead of instance()).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <thread>

#include <gtest/gtest.h>

#include "ThreadPool.hpp"

namespace {

    using tinycoder::ThreadPool;
    using tinycoder::ThreadPoolBinding;

    TEST(ThreadPoolOwnership, BindingIsScopedAndRestored) {
        ThreadPool pool;
        pool.initialize(2);

        // Nothing bound: current() degrades to the process-wide instance.
        EXPECT_EQ(ThreadPool::boundCurrent(), nullptr);
        EXPECT_EQ(&ThreadPool::current(), &ThreadPool::instance());

        {
            ThreadPoolBinding binding(&pool);
            EXPECT_EQ(&ThreadPool::current(), &pool);

            // A null binding (a Model that has no pool yet) must not clobber an
            // outer binding.
            {
                ThreadPoolBinding inner(nullptr);
                EXPECT_EQ(&ThreadPool::current(), &pool);
            }
            EXPECT_EQ(&ThreadPool::current(), &pool);
        }

        EXPECT_EQ(ThreadPool::boundCurrent(), nullptr);
        EXPECT_EQ(&ThreadPool::current(), &ThreadPool::instance());
    }

    TEST(ThreadPoolOwnership, WorkersResolveToTheirOwnPool) {
        ThreadPool poolA;
        ThreadPool poolB;
        poolA.initialize(2);
        poolB.initialize(2);

        std::atomic<int> wrongA{0};
        std::atomic<int> ranA{0};
        {
            ThreadPoolBinding binding(&poolA);
            poolA.parallelFor(0, 64, [&](uint32_t) {
                if (&ThreadPool::current() != &poolA) {
                    wrongA.fetch_add(1, std::memory_order_relaxed);
                }
                ranA.fetch_add(1, std::memory_order_relaxed);
            });
        }

        std::atomic<int> wrongB{0};
        std::atomic<int> ranB{0};
        {
            ThreadPoolBinding binding(&poolB);
            poolB.parallelFor(0, 64, [&](uint32_t) {
                if (&ThreadPool::current() != &poolB) {
                    wrongB.fetch_add(1, std::memory_order_relaxed);
                }
                ranB.fetch_add(1, std::memory_order_relaxed);
            });
        }

        EXPECT_EQ(ranA.load(), 64);
        EXPECT_EQ(ranB.load(), 64);
        EXPECT_EQ(wrongA.load(), 0) << "a worker used the wrong pool for A";
        EXPECT_EQ(wrongB.load(), 0) << "a worker used the wrong pool for B";
    }

    // The decode thread cap (ThreadPool::ActiveThreadCap). Every dispatch
    // type must visit each index exactly once while a cap is in force, no
    // worker outside the cap may take part, and the pool must return to its
    // full thread count once the cap goes out of scope.
    class ThreadPoolCapTest : public ::testing::Test {
    protected:
        void SetUp() override {
            pool_ = std::make_unique<ThreadPool>();
            pool_->initialize(8);
        }

        void TearDown() override { pool_.reset(); }

        // Records the distinct threads that ran a task body.
        struct ThreadRecorder {
            void record() {
                std::lock_guard<std::mutex> lock(mutex);
                ids.insert(std::this_thread::get_id());
            }

            // Distinct threads other than the dispatching (main) thread.
            size_t workersExcept(std::thread::id main) {
                std::lock_guard<std::mutex> lock(mutex);
                size_t n = ids.count(main) ? ids.size() - 1 : ids.size();
                return n;
            }

            std::mutex mutex;
            std::set<std::thread::id> ids;
        };

        std::unique_ptr<ThreadPool> pool_;
    };

    TEST_F(ThreadPoolCapTest, CapLimitsParticipantsAndVisitsEveryIndex) {
        constexpr uint32_t n = 1000;
        // initialize() clamps the requested thread count to the physical cores
        // of the NUMA node (SMT siblings are not used), so a cap above the
        // pool's own thread count is clamped to it by ActiveThreadCap too.
        const uint32_t poolThreads = pool_->numThreads();
        for (uint32_t cap: {2u, 4u, 8u}) {
            const uint32_t expected = std::min(cap, poolThreads);
            std::atomic<int> visited{0};
            ThreadRecorder recorder;
            auto body = [&](uint32_t) {
                visited.fetch_add(1, std::memory_order_relaxed);
                recorder.record();
            };
            SCOPED_TRACE(::testing::Message() << "cap = " << cap);
            {
                ThreadPool::ActiveThreadCap c(*pool_, cap);
                EXPECT_EQ(pool_->activeThreads(), expected);
                pool_->parallelFor(0, n, body);
                pool_->parallelForSlab(0, n, body);
                pool_->parallelForChunks(32, body);
                pool_->parallelForSteal(0, n, 4, body);
                pool_->parallelForSlab2(0, n, body, [] {}, 0, n, body);
                pool_->parallelForSteal2(0, n, 4, body, [] {}, 0, n, 4, body);
            }
            EXPECT_EQ(pool_->activeThreads(), pool_->numThreads());
            // parallelFor, parallelForSlab, parallelForChunks (32), parallelForSteal
            // visit n each; the two two-phase dispatches visit n in each phase.
            EXPECT_EQ(visited.load(), 7 * static_cast<int>(n) + 32);
            // No worker outside the cap may take part: the main thread plus at
            // most (expected - 1) workers.
            EXPECT_LE(recorder.workersExcept(std::this_thread::get_id()),
                      static_cast<size_t>(expected - 1));
        }
    }

    TEST_F(ThreadPoolCapTest, CapOfZeroRestoresFullPool) {
        ThreadPool::ActiveThreadCap c(*pool_, 0);
        EXPECT_EQ(pool_->activeThreads(), pool_->numThreads());
        std::atomic<int> visited{0};
        pool_->parallelFor(0, 256, [&](uint32_t) { visited.fetch_add(1); });
        EXPECT_EQ(visited.load(), 256);
    }

    TEST_F(ThreadPoolCapTest, NestingRestoresTheOuterCap) {
        // Both caps are clamped to the pool's own thread count (see SetUp).
        const uint32_t poolThreads = pool_->numThreads();
        const uint32_t outerCap = std::min(4u, poolThreads);
        const uint32_t innerCap = std::min(6u, poolThreads);
        std::optional<ThreadPool::ActiveThreadCap> outer;
        outer.emplace(*pool_, 4);
        {
            ThreadPool::ActiveThreadCap inner(*pool_, 6);
            EXPECT_EQ(pool_->activeThreads(), innerCap);
        }
        EXPECT_EQ(pool_->activeThreads(), outerCap);
    }

    TEST_F(ThreadPoolCapTest, ExcludedWorkersRejoinWhenCapLifted) {
        // A body with a dependency chain, so one thread cannot drain the whole
        // range before the others are scheduled: a worker woken from the
        // condition variable needs tens of microseconds, and an empty body lets
        // the main thread finish 500 indices in less than that.
        volatile float sink = 0.0f;
        auto work = [&](uint32_t) {
            float a = 1.0f;
            for (int i = 0; i < 20000; ++i) {
                a = a * 1.0000001f + 0.5f;
            }
            sink = sink + a;
        };
        ThreadRecorder capped;
        {
            ThreadPool::ActiveThreadCap c(*pool_, 2);
            pool_->parallelFor(0, 512, work);
            pool_->parallelFor(0, 512, [&](uint32_t) { capped.record(); });
            EXPECT_LE(capped.workersExcept(std::this_thread::get_id()), 1u);
        }
        // An excluded worker sleeps in 100 us intervals and re-checks the cap, so
        // it is back to spinning well inside 20 ms. Then the full pool takes part.
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        ThreadRecorder full;
        pool_->parallelFor(0, 512, [&](uint32_t) { work(0); full.record(); });
        EXPECT_EQ(full.workersExcept(std::this_thread::get_id()), pool_->numThreads() - 1);
    }

}// namespace
