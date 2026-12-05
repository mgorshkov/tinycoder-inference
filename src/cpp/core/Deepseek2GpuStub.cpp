#include "Deepseek2Gpu.hpp"

#include <cstdio>

// Stub: the CUDA implementation lives in Deepseek2Gpu.cu and replaces this
// translation unit's definitions when ENABLE_CUDA is on.  Until then every call
// refuses, so the CPU fallback keeps the model correct and the parity test
// fails loudly instead of silently measuring a CPU path dressed as a GPU one.
namespace tinycoder::deepseek2gpu {

    bool available() {
        return false;
    }

    bool gemv(uint32_t /*type*/, const void * /*hostWeights*/, uint32_t /*rows*/,
              uint32_t /*cols*/, const float * /*hostX*/, float * /*hostOut*/) {
        return false;
    }

    void clear() {}

}// namespace tinycoder::deepseek2gpu
