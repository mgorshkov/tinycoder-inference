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

    bool headBatchGemv(uint32_t /*type*/, const void * /*hostWeights*/,
                       uint32_t /*nHeads*/, uint32_t /*rows*/, uint32_t /*cols*/,
                       const float * /*hostX*/, float * /*hostOut*/) {
        return false;
    }

    bool headBatchGemvPadded(uint32_t, const void *, uint32_t, uint32_t, uint32_t,
                             uint32_t, const float *, float *) {
        return false;
    }

    bool expertBatchGemv(uint32_t, const void *, uint32_t, uint32_t, const int32_t *,
                         uint32_t, uint32_t, const float *, float *) {
        return false;
    }

    bool mlaAttnDecode(const float *, uint32_t, const float *, const float *, uint32_t,
                       uint32_t, uint32_t, float, float *, uint32_t) {
        return false;
    }

    bool kvInit(uint32_t, uint32_t) { return false; }
    bool kvStoreRow(uint32_t, uint32_t, const float *) { return false; }
    bool kvAttend(uint32_t, const float *, uint32_t, uint32_t, uint32_t, float, float *) {
        return false;
    }

    bool kvAttendDev(uint32_t, const float *, uint32_t, uint32_t, uint32_t, float, float *) {
        return false;
    }

    void clear() {}

    bool residentAvailable() { return false; }

    int residentForward(const Model &, const std::vector<int32_t> &, uint32_t, bool,
                        float *, std::string *outErr) {
        if (outErr != nullptr) *outErr = "no CUDA build";
        return 0;
    }

    void residentReset() {}

}// namespace tinycoder::deepseek2gpu
