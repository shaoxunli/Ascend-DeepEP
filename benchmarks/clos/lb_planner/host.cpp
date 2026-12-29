#include "statistics.h"

#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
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

bool ValidEP(int ep)
{
    return ep == 64 || ep == 128 || ep == 256 || ep == 512;
}

constexpr size_t kTopkBytes = size_t(kMaxRoutes) * sizeof(int64_t);
constexpr size_t kTableBytes = size_t(kRanks) * kExperts * sizeof(int32_t);
constexpr size_t kWorkBytes = size_t(kWorkspace) * sizeof(int32_t);
static_assert((2 * kRanks + kStatus) * sizeof(int32_t) <= kOutputBytes);

struct Runner {
    int device = -1;
    bool initialized = false;
    aclrtStream stream = nullptr;
    aclrtEvent start = nullptr, stop = nullptr;
    void* input = nullptr;
    void* output = nullptr;
    void* routes = nullptr;
    void* table = nullptr;
    void* work = nullptr;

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
        if (work) ok &= aclrtFree(work) == ACL_SUCCESS;
        if (table) ok &= aclrtFree(table) == ACL_SUCCESS;
        if (routes) ok &= aclrtFree(routes) == ACL_SUCCESS;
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
        if (!ValidEP(c.ep) ||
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

    void Pipeline(Config c, int rank, int tokens, const int64_t* topk, const int32_t* peers,
                  int warmup, int iterations, int samples, float* times, int32_t* actual, int32_t* statistics)
    {
        if (!ValidEP(c.ep) || rank < 0 || rank >= c.ep || c.bp < 0 || c.bp > 10000 ||
            tokens < 0 || tokens > kMaxTokens || warmup < 0 || iterations < 1 || samples < 1)
            throw std::invalid_argument("invalid pipeline configuration");
        for (int i = 0; i < tokens * kTopK; ++i)
            if (topk[i] < -1 || topk[i] >= kExperts) throw std::invalid_argument("invalid expert");
        for (int r = 0; r < c.ep; ++r) {
            if (r == rank) continue;  // Poisoned on entry. The local kernel must produce this row.
            int64_t total = 0;
            for (int e = 0; e < kExperts; ++e) {
                const int n = peers[r * kExperts + e];
                if (n < 0) throw std::invalid_argument("negative peer count");
                total += n;
            }
            if (total > kMaxRoutes) throw std::invalid_argument("too many peer routes");
        }
        if (!routes) ACL(aclrtMalloc(&routes, kTopkBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        if (!table) ACL(aclrtMalloc(&table, kTableBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        if (!work) ACL(aclrtMalloc(&work, kWorkBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        const size_t input_bytes = size_t(tokens) * kTopK * sizeof(int64_t);
        const size_t table_bytes = size_t(c.ep) * kExperts * sizeof(int32_t);
        const size_t words = 2 * c.ep + kStatus, bytes = words * sizeof(int32_t);
        if (input_bytes) ACL(aclrtMemcpy(routes, kTopkBytes, topk, input_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        ACL(aclrtMemcpy(table, kTableBytes, peers, table_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        auto* gathered = static_cast<int32_t*>(table);
        auto* local = gathered + size_t(rank) * kExperts;
        auto* ws = static_cast<int32_t*>(work);
        auto launch = [&] {
            launch_local(stream, static_cast<int64_t*>(routes), tokens, ws, local);
            launch_global_plan(stream, c, rank, gathered, ws, static_cast<int32_t*>(output));
        };
        for (int i = 0; i < warmup; ++i) launch();
        ACL(aclrtSynchronizeStream(stream));
        for (int i = 0; i < samples; ++i) {
            ACL(aclrtMemset(local, kExperts * 4, 0xa5, kExperts * 4));
            ACL(aclrtMemset(work, kWorkBytes, 0xa5, kWorkBytes));
            ACL(aclrtMemset(output, kOutputBytes, 0xa5, bytes));
            ACL(aclrtRecordEvent(start, stream));
            for (int j = 0; j < iterations; ++j) launch();
            ACL(aclrtRecordEvent(stop, stream));
            ACL(aclrtSynchronizeStream(stream));
            float ms = 0;
            ACL(aclrtEventElapsedTime(&ms, start, stop));
            times[i] = ms * 1000.0f / iterations;
            ACL(aclrtMemcpy(actual + i * words, bytes, output, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
            auto* stats = statistics + size_t(i) * kWorkspace;
            ACL(aclrtMemcpy(stats, kWorkBytes, work, kWorkBytes, ACL_MEMCPY_DEVICE_TO_HOST));
            ACL(aclrtMemcpy(stats + kLocal, kExperts * 4, local, kExperts * 4, ACL_MEMCPY_DEVICE_TO_HOST));
        }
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

extern "C" int planner_pipeline(void* ctx, int ep, int bp, int rank, int tokens, const int64_t* topk,
                                const int32_t* peers, int warmup, int iterations, int samples,
                                float* times, int32_t* actual, int32_t* statistics)
{
    try {
        static_cast<Runner*>(ctx)->Pipeline({ep, bp}, rank, tokens, topk, peers, warmup, iterations,
                                            samples, times, actual, statistics);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "planner_pipeline: %s\n", e.what());
        return 1;
    }
}

// Device pointers owned by the caller. All ranks must enqueue with the same EP and tolerance.
// No stream synchronization, allocation or host-side trigger decision in the distributed path.
extern "C" int planner_pipeline_enqueue(aclrtStream stream, HcclComm comm, int ep, int bp, int tokens,
                                       const int64_t* topk, int32_t* workspace, int32_t* gathered, int32_t* output)
{
    uint32_t size = 0, rank = 0;
    if (!comm || !topk || !workspace || !gathered || !output || !ValidEP(ep) ||
        bp < 0 || bp > 10000 || tokens < 0 || tokens > lb::kMaxTokens ||
        !HcclGetRankSize || !HcclGetRankId || HcclGetRankSize(comm, &size) != HCCL_SUCCESS ||
        size != uint32_t(ep) || HcclGetRankId(comm, &rank) != HCCL_SUCCESS || rank >= size) return -1;
    auto* local = workspace + lb::kLocal;
    lb::launch_local(stream, topk, tokens, workspace, local);
    const auto rc = HcclAllGather(local, gathered, lb::kExperts, HCCL_DATA_TYPE_INT32, comm, stream);
    if (rc != HCCL_SUCCESS) return int(rc);
    lb::launch_global_plan(stream, {ep, bp}, int(rank), gathered, workspace, output);
    return 0;
}
