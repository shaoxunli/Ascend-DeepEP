#include "case.h"
#include <acl/acl.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using namespace scale_bench;

void Check(aclError code, const char* operation)
{
    if (code == ACL_SUCCESS) return;
    const char* message = aclGetRecentErrMsg();
    std::fprintf(stderr, "%s failed (%d) %s\n", operation, int(code), message ? message : "");
    throw std::runtime_error(operation);
}
#define ACL(call) Check((call), #call)

struct Device {
    void* ptr = nullptr;
    size_t size;
    explicit Device(size_t bytes) : size(bytes) { ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_HUGE_FIRST)); }
    ~Device() { if (ptr) aclrtFree(ptr); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    uint8_t* data() const { return static_cast<uint8_t*>(ptr); }
    void upload(const void* src) const { ACL(aclrtMemcpy(ptr, size, src, size, ACL_MEMCPY_HOST_TO_DEVICE)); }
    void download(void* dst, size_t offset, size_t bytes) const
    {
        if (bytes > size || offset > size - bytes) throw std::out_of_range("D2H bounds");
        ACL(aclrtMemcpy(dst, bytes, data() + offset, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    }
    void fill(int value) const
    {
        constexpr size_t chunk = 128ULL << 20;
        for (size_t i = 0; i < size; i += chunk)
            ACL(aclrtMemset(data() + i, size - i, value, std::min(chunk, size - i)));
    }
};

aclrtStream stream = nullptr;
aclrtEvent start_event = nullptr, end_event = nullptr;

uint32_t Pitch(size_t words)
{
    if (words > UINT32_MAX - 31U) throw std::overflow_error("word pitch");
    return uint32_t((words + 31) / 32 * 32);
}

void Measure(Input c, const uint32_t* input, const int32_t* plan, const int32_t* prefixes,
             uint32_t* actual, size_t result_words, float* elapsed_ms, uint64_t* cycles)
{
    if (c.variant > FlatScalar || c.path > Sender || !c.cores || c.cores > 32 || !c.world || c.world > 512 ||
        !c.peers || c.peers > 64 || (c.workers != 1 && c.workers != 2) || !c.tokens || c.tokens > 16384 ||
        !c.cols || c.cols > 64 || c.src_offset > 3 || !c.plan_stride || c.plan_stride > c.tokens + 7 ||
        (c.slots != 1 && c.slots != 4) || !c.inner || c.inner % c.slots || !c.iterations ||
        (c.path <= Self && c.world != 1) ||
        (c.path == Sender && c.cores != (c.world - 1 + c.peers - 1) / c.peers * c.workers))
        throw std::invalid_argument("invalid tiling");

    const size_t row_span = size_t(c.tokens) * c.cols;
    const uint32_t src_pitch = Pitch(row_span + c.src_offset);
    if (uint64_t(c.tokens - 1) * c.token_stride + uint64_t(c.cols - 1) * c.scale_stride >= row_span)
        throw std::invalid_argument("source strides");
    const uint32_t first = c.path <= Self ? 0 : 1;
    size_t largest = 0, packed = 0;
    for (uint32_t p = first; p < c.world; ++p) {
        uint32_t prev = 0;
        for (uint32_t ch = 0; ch < kChannels; ++ch) {
            const uint32_t end = prefixes[p * kChannels + ch];
            if (end < prev || end > c.tokens || end - prev > c.plan_stride)
                throw std::invalid_argument("prefix bounds");
            prev = end;
        }
        const size_t words = size_t(prev) * c.cols + 2 * kGuard;
        largest = std::max(largest, words);
        packed += words;
    }
    if (packed * c.slots != result_words || (first && largest > row_span))
        throw std::invalid_argument("guarded output bounds");

    // Sparse workloads can rotate in the holes between peers without changing peer strides.
    const size_t small = Pitch(largest);
    const uint32_t dst_pitch = first && small * c.slots <= row_span
        ? uint32_t(small) : Pitch(c.world * row_span + 2 * kGuard);
    const size_t dst_words = size_t(c.slots - 1) * dst_pitch + (c.world - 1) * row_span + largest;
    const Tiling t{c, src_pitch, dst_pitch};
    Device src(size_t(src_pitch) * c.slots * 4), dst(dst_words * 4);
    Device ids(size_t(c.world) * kChannels * c.plan_stride * 4), prefix(size_t(c.world) * kChannels * 4);
    Device ticks(size_t(c.cores) * kCoreWords * sizeof(uint64_t));
    const uint32_t width = (c.variant <= Scalar16 || c.variant == FlatScalar) ? 1 : c.variant == Quad ? 4 : 2;
    if (width > 1 && (c.scale_stride != 1 || c.token_stride % width || c.cols % width ||
                      uintptr_t(src.data() + c.src_offset * 4) % (width * 4) || uintptr_t(dst.ptr) % (width * 4)))
        throw std::invalid_argument("vector alignment");
    src.upload(input);
    ids.upload(plan);
    prefix.upload(prefixes);
    auto launch = [&]() { launch_gather(stream, t, src.data(), dst.data(), ids.data(), prefix.data(), ticks.data()); };
    for (uint32_t i = 0; i < c.warmup; ++i) launch();
    ACL(aclrtSynchronizeStream(stream));

    std::vector<uint64_t> stamps(size_t(c.cores) * kCoreWords);
    dst.fill(0xa5);
    for (uint32_t i = 0; i < c.iterations; ++i) {
        ticks.fill(0);
        ACL(aclrtRecordEvent(start_event, stream));
        launch();
        ACL(aclrtRecordEvent(end_event, stream));
        ACL(aclrtSynchronizeStream(stream));
        ACL(aclrtEventElapsedTime(elapsed_ms + i, start_event, end_event));
        ticks.download(stamps.data(), 0, ticks.size);
        uint64_t longest = 0;
        for (uint32_t core = 0; core < c.cores; ++core) {
            const auto* line = stamps.data() + kCoreWords * core;
            if (line[1] <= line[0]) throw std::runtime_error("empty or invalid AIV timestamps");
            longest = std::max(longest, line[1] - line[0]);
        }
        cycles[i] = longest;
    }
    // Copy only live rows plus both 128-byte canaries, never EP * token_capacity over PCIe.
    for (uint32_t s = 0; s < c.slots; ++s) {
        for (uint32_t p = first; p < c.world; ++p) {
            const size_t n = size_t(prefixes[(p + 1) * kChannels - 1]) * c.cols + 2 * kGuard;
            dst.download(actual, (size_t(s) * dst_pitch + p * row_span) * 4, n * 4);
            actual += n;
        }
    }
}
}  // namespace

extern "C" int bench_close(int device);

extern "C" int bench_open(int device)
{
    bool initialized = false, selected = false;
    try {
        ACL(aclInit(nullptr));
        initialized = true;
        ACL(aclrtSetDevice(device));
        selected = true;
        ACL(aclrtCreateStream(&stream));
        ACL(aclrtCreateEvent(&start_event));
        ACL(aclrtCreateEvent(&end_event));
        return 0;
    } catch (const std::exception&) {
        if (selected) bench_close(device);
        else if (initialized) aclFinalize();
        return 1;
    }
}

extern "C" int bench_run(const scale_bench::Input* spec, const uint32_t* input, const int32_t* plan,
                         const int32_t* prefixes, uint32_t* actual, size_t words, float* ms, uint64_t* cycles)
{
    try {
        Measure(*spec, input, plan, prefixes, actual, words, ms, cycles);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SIMT gather: %s\n", error.what());
        return 1;
    }
}

extern "C" int bench_close(int device)
{
    int failed = 0;
    if (end_event) failed |= aclrtDestroyEvent(end_event) != ACL_SUCCESS;
    if (start_event) failed |= aclrtDestroyEvent(start_event) != ACL_SUCCESS;
    if (stream) failed |= aclrtDestroyStream(stream) != ACL_SUCCESS;
    failed |= aclrtResetDevice(device) != ACL_SUCCESS;
    failed |= aclFinalize() != ACL_SUCCESS;
    return failed;
}
