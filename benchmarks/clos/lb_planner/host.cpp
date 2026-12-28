#include "planner.h"

#include <acl/acl.h>
#include <cstddef>
#include <cstdio>
#include <new>
#include <stdexcept>

namespace {
using namespace lb;
constexpr size_t kInputBytes = kExperts * sizeof(int32_t);
constexpr size_t kOutputBytes = (kTraceWords + 2 * kRanks) * sizeof(int32_t);

void Check(aclError status, const char* operation)
{
    if (status == ACL_SUCCESS) return;
    const char* detail = aclGetRecentErrMsg();
    std::fprintf(stderr, "%s failed (%d) %s\n", operation, int(status), detail ? detail : "");
    throw std::runtime_error(operation);
}
#define ACL(call) Check((call), #call)

struct Runner {
    int device = -1;
    bool initialized = false;
    aclrtStream stream = nullptr;
    aclrtEvent start = nullptr, stop = nullptr;
    void* input = nullptr;
    void* output = nullptr;

    void Open(int id)
    {
        ACL(aclInit(nullptr));
        initialized = true;
        ACL(aclrtSetDevice(id));
        device = id;
        ACL(aclrtCreateStream(&stream));
        ACL(aclrtCreateEvent(&start));
        ACL(aclrtCreateEvent(&stop));
        ACL(aclrtMalloc(&input, kInputBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL(aclrtMalloc(&output, kOutputBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    bool Close()
    {
        bool ok = true;
        if (stream) ok &= aclrtSynchronizeStream(stream) == ACL_SUCCESS;
        if (output) ok &= aclrtFree(output) == ACL_SUCCESS;
        if (input) ok &= aclrtFree(input) == ACL_SUCCESS;
        if (stop) ok &= aclrtDestroyEvent(stop) == ACL_SUCCESS;
        if (start) ok &= aclrtDestroyEvent(start) == ACL_SUCCESS;
        if (stream) ok &= aclrtDestroyStream(stream) == ACL_SUCCESS;
        if (device >= 0) ok &= aclrtResetDevice(device) == ACL_SUCCESS;
        if (initialized) ok &= aclFinalize() == ACL_SUCCESS;
        return ok;
    }

    void Measure(Config c, const int32_t* counts, int warmup, int iterations, int samples,
                 float* event_us, int32_t* actual, int32_t* trace)
    {
        if ((c.ep != 64 && c.ep != 128 && c.ep != 256 && c.ep != 512) ||
            c.bp < 0 || c.bp > 10000 || warmup < 0 || iterations < 1 || samples < 1)
            throw std::invalid_argument("invalid planner or timing configuration");
        int64_t blocks = 0;
        for (int e = 0; e < kExperts; ++e) {
            if (counts[e] < 0) throw std::invalid_argument("negative expert count");
            blocks += (int64_t(counts[e]) + kAlign - 1) / kAlign;
        }
        if (blocks >= (1 << 20)) throw std::invalid_argument("load exceeds packed key range");

        const size_t bytes = size_t(2 * c.ep) * sizeof(int32_t);
        const size_t diagnostic_bytes = bytes + kTraceWords * sizeof(int32_t);
        ACL(aclrtMemcpy(input, kInputBytes, counts, kInputBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        auto launch = [&](bool diagnostic) {
            launch_lb(stream, c, static_cast<uint8_t*>(input), static_cast<uint8_t*>(output), diagnostic);
        };
        for (int i = 0; i < warmup; ++i) launch(false);
        ACL(aclrtSynchronizeStream(stream));
        for (int i = 0; i < samples; ++i) {
            ACL(aclrtMemset(output, kOutputBytes, 0xa5, bytes));
            ACL(aclrtRecordEvent(start, stream));
            for (int j = 0; j < iterations; ++j) launch(false);
            ACL(aclrtRecordEvent(stop, stream));
            ACL(aclrtSynchronizeStream(stream));
            float ms = 0;
            ACL(aclrtEventElapsedTime(&ms, start, stop));
            event_us[i] = ms * 1000.0f / iterations;
            ACL(aclrtMemcpy(actual + size_t(i) * 2 * c.ep, bytes, output, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        }
        ACL(aclrtMemset(output, kOutputBytes, 0xa5, diagnostic_bytes));
        launch(true);
        ACL(aclrtSynchronizeStream(stream));
        ACL(aclrtMemcpy(trace, diagnostic_bytes, output, diagnostic_bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    }
};
}  // namespace

extern "C" void* planner_open(int device)
{
    auto* runner = new (std::nothrow) Runner;
    if (!runner) return nullptr;
    try {
        runner->Open(device);
        return runner;
    } catch (const std::exception&) {
        runner->Close();
        delete runner;
        return nullptr;
    }
}

extern "C" int planner_run(void* ctx, int ep, int bp, const int32_t* counts, int warmup,
                           int iterations, int samples, float* event_us, int32_t* actual, int32_t* trace)
{
    try {
        static_cast<Runner*>(ctx)->Measure({ep, bp}, counts, warmup, iterations, samples, event_us, actual, trace);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "planner_run: %s\n", e.what());
        return 1;
    }
}

extern "C" int planner_close(void* ctx)
{
    auto* runner = static_cast<Runner*>(ctx);
    const bool ok = runner->Close();
    delete runner;
    return ok ? 0 : 1;
}
