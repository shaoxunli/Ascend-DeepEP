#include <acl/acl.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include "common/launch.h"
#include "common/types.h"
#include "notify.h"
#include "peer_stride.h"

namespace lb {
void seed_peers(void*, uint8_t*, int32_t*, Params, int);
}

namespace {
using namespace lb;
void check(aclError error, const char* name)
{
    if (error == ACL_SUCCESS) return;
    std::fprintf(stderr, "%s failed (%d) %s\n", name, int(error), aclGetRecentErrMsg());
    throw std::runtime_error(name);
}
#define ACL(expr) check((expr), #expr)

template<class T> uint8_t* addr(T* x) { return reinterpret_cast<uint8_t*>(x); }

struct Original {
    int32_t scratch[kCores * (kRanks + kExperts)];
    int32_t prefix[kRanks * kRanks];
    int32_t experts[kExperts];
};

struct Runner {
    aclrtStream stream{};
    aclrtEvent begin{}, end{};
    int64_t* topk{};
    int32_t* seed{};
    uint8_t* peers{};
    Work* w{};
    Original* orig{};
    int device = -1;
    bool initialized = false;

    template<class T> void alloc(T*& ptr, size_t n = 1) {
        ACL(aclrtMalloc(reinterpret_cast<void**>(&ptr), sizeof(T)*n, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    void open(int id) {
        ACL(aclInit(nullptr));
        initialized = true;
        const char* requested = std::getenv("ASCEND_RT_VISIBLE_DEVICES");
        int32_t physical = -1;
        ACL(aclrtGetPhyDevIdByUserDevId(id, &physical));
        std::fprintf(stderr, "ACL device %d maps to physical card %d\n", id, physical);
        if (!requested || std::atoi(requested) != physical)
            throw std::runtime_error("visible device mapping differs from the selected card");
        ACL(aclrtSetDevice(id));
        device = id;
        ACL(aclrtCreateStream(&stream));
        ACL(aclrtCreateEvent(&begin));
        ACL(aclrtCreateEvent(&end));
        alloc(topk,kMaxRoutes);
        alloc(seed,size_t(kRanks)*kPeerRow);
        alloc(peers,size_t(kRanks)*kReplayPeerBytes);
        alloc(w);
        alloc(orig);
    }
    bool close() {
        bool ok = true;
        if (stream) ok &= aclrtSynchronizeStream(stream) == ACL_SUCCESS;
        for (auto ptr : {addr(orig),addr(w),peers,addr(seed),addr(topk)})
            if (ptr) ok &= aclrtFree(ptr) == ACL_SUCCESS;
        if (end) ok &= aclrtDestroyEvent(end) == ACL_SUCCESS;
        if (begin) ok &= aclrtDestroyEvent(begin) == ACL_SUCCESS;
        if (stream) ok &= aclrtDestroyStream(stream) == ACL_SUCCESS;
        if (device >= 0) ok &= aclrtResetDevice(device) == ACL_SUCCESS;
        if (initialized) ok &= aclFinalize() == ACL_SUCCESS;
        return ok;
    }
    void measure(Params p, int mode, const int64_t* input, const int32_t* rows, int warmup,
                 int iterations, int samples, float* times, int32_t* values, size_t cap) {
        if (!valid(p) || mode < 0 || mode > 2 || !rows || !input || !values || !times ||
            iterations <= 0 || samples <= 0 || warmup < 0) throw std::invalid_argument("invalid input");
        auto& o = w->result;
        uint8_t* local = peers + int64_t(p.rank)*kReplayPeerBytes;
        auto size = size_t(p.tokens)*kTopK*sizeof(int64_t);
        if (size) ACL(aclrtMemcpy(topk,size,input,size,ACL_MEMCPY_HOST_TO_DEVICE));
        size = size_t(p.ep)*kPeerRow*sizeof(int32_t);
        ACL(aclrtMemcpy(seed,size,rows,size,ACL_MEMCPY_HOST_TO_DEVICE));
        ACL(aclrtMemset(w,sizeof(Work),0xa5,sizeof(Work)));
        ACL(aclrtMemset(local,kReplayPeerBytes,0xa5,kReplayPeerBytes));
        seed_peers(stream,peers,seed,p,mode != 2);

        ascend_deepep::DispatchTilingData td{};
        td.rank = p.rank;
        td.world_size = td.rank_stride = p.ep;
        td.num_experts = td.expert_stride = kExperts;
        td.num_local_experts = kExperts/p.ep;
        td.num_tokens = p.tokens;
        td.num_channels = td.channel_stride = td.block_dim = kCores;
        td.num_topk = kTopK;
        td.expert_alignment = kAlign;
        td.needs_notify_entry_barrier = 1;
        td.v2_rank_prefix = uintptr_t(o.inclusive);
        td.v2_expert_prefix = uintptr_t(o.aligned);
        td.notify_host_counts = uintptr_t(o.packed);
        ascend_deepep::DispatchLayoutTilingData layout{
            td.rank,td.world_size,td.num_tokens,kTopK,kExperts,kCores,td.rank_stride,kExperts};
        auto generate = [&]() {
            dispatch_layout_simt_kernel_do(kCores,stream,addr(topk),addr(orig->scratch),addr(o.send_counts),
                                           addr(orig->experts),w->mask,addr(&layout),0);
        };
        auto enqueue = [&]() {
            if (mode == 2) {
                if (lb_notify_enqueue(stream,p,topk,w,reinterpret_cast<Publication*>(local),nullptr))
                    throw std::runtime_error("lb_notify_enqueue failed");
            } else {
                if (mode == 1) generate();
                notify_dispatch_plan_kernel_do(kCores,stream,addr(o.send_counts),addr(orig->experts),
                    w->mask,local,addr(orig->prefix),addr(o.send),addr(o.recv),addr(o.total),addr(o.experts),
                    addr(o.list),addr(o.head),addr(&td),0);
            }
        };
        if (mode == 0) generate();
        for (int i = 0; i < warmup; ++i) enqueue();
        ACL(aclrtSynchronizeStream(stream));
        std::vector<int32_t> snapshot;
        const int home = kExperts/p.ep + int(mode == 2);
        const size_t stride = ((p.tokens+kCores-1)/kCores+7)/8*8;
        const size_t length = size_t(p.tokens)*p.ep;
        const size_t lists = size_t(p.ep)*kCores*stride;
        for (int i = 0; i < samples; ++i) {
            ACL(aclrtRecordEvent(begin,stream));
            for (int j = 0; j < iterations; ++j) enqueue();
            ACL(aclrtRecordEvent(end,stream));
            ACL(aclrtSynchronizeStream(stream));
            float ms = 0;
            ACL(aclrtEventElapsedTime(&ms,begin,end));
            times[i] = ms*1000.f/iterations;
            // Check interval-to-interval stability on the control outputs.
            const size_t control = sizeof(Notify) - offsetof(Notify,send);
            std::vector<int32_t> current(control/4);
            ACL(aclrtMemcpy(current.data(),control,o.send,control,ACL_MEMCPY_DEVICE_TO_HOST));
            if (i && current != snapshot) throw std::runtime_error("unstable Notify outputs");
            snapshot.swap(current);
        }
        if (mode != 2) {
            // Notify only consumes the local expert slice of each source.
            // Check the complete SIMT histogram against this source's CPU row.
            std::vector<int32_t> hits(kExperts);
            ACL(aclrtMemcpy(hits.data(),sizeof(orig->experts),orig->experts,sizeof(orig->experts),
                            ACL_MEMCPY_DEVICE_TO_HOST));
            const int32_t* expected = rows + size_t(p.rank)*kPeerRow;
            for (int e = 0; e < kExperts; ++e) {
                if (hits[e] == expected[e]) continue;
                std::fprintf(stderr,"layout expert[%d]: got %d, expected %d\n",e,hits[e],expected[e]);
                throw std::runtime_error("SIMT layout histogram mismatch");
            }
        }
        auto emit = [&](const void* from, size_t n) {
            if (cap < n) throw std::runtime_error("short result buffer");
            if (n) ACL(aclrtMemcpy(values,4*n,from,4*n,ACL_MEMCPY_DEVICE_TO_HOST));
            values += n;
            cap -= n;
        };
        // The CPU oracle sees the private matrices. Also check every
        // published column, including those never read by the replay rank.
        auto emit_prefix = [&](const int32_t* from, size_t offset, size_t n, const char* name) {
            const int32_t* result = values;
            emit(from,n);
            std::vector<int32_t> published(n);
            const size_t bytes = n * sizeof(int32_t);
            ACL(aclrtMemcpy(published.data(),bytes,local + offset,bytes,ACL_MEMCPY_DEVICE_TO_HOST));
            for (size_t i = 0; i < n; ++i) {
                if (published[i] == result[i]) continue;
                std::fprintf(stderr, "%s[%zu] published %d, private %d\n", name, i, published[i], result[i]);
                throw std::runtime_error("published prefix mismatch");
            }
        };
        emit(o.total,1);
        emit(o.experts,home);
        emit(o.aligned,home);
        emit(o.packed,home+1);
        emit(o.inclusive,p.ep);
        emit(o.send_counts,p.ep);
        const size_t channel_offset = mode == 2 ? offsetof(Publication,channels) : size_t(p.ep)*p.ep*sizeof(int32_t);
        emit_prefix(o.send,channel_offset,p.ep*kCores,"channel_prefix");
        emit(o.recv,p.ep*kCores);
        emit(w->mask,length/4);
        emit(o.head,length);
        emit(o.list,lists);
        if (mode == 2) {
            emit(o.starts,p.ep);
            emit(w->stats,kLocal);
            // local() publishes directly into the symmetric row, not kLocal.
            emit(w->gathered+p.rank*kExperts,kExperts);
            emit(w->stats+kGlobal,2*kExperts);
            emit(w->plan,2*p.ep+kStatus);
            emit(w->physical,2*p.tokens*kTopK);
        } else {
            emit_prefix(orig->prefix,0,p.ep*p.ep,"rank_prefix");
        }
        if (cap) throw std::runtime_error("unexpected result shape");
    }
};
} // namespace

extern "C" void* replay_open(int device) {
    auto* r = new Runner;
    try { r->open(device); return r; }
    catch (...) { r->close(); delete r; return nullptr; }
}
extern "C" int replay_close(void* ptr) {
    auto* r = static_cast<Runner*>(ptr);
    bool ok = r->close();
    delete r;
    return ok ? 0 : -1;
}
extern "C" int replay_measure(void* ptr, int ep, int rank, int tokens, int bp, int mode,
                              const int64_t* topk, const int32_t* rows, int warmup, int iterations,
                              int samples, float* times, int32_t* result, size_t words) {
    try {
        static_cast<Runner*>(ptr)->measure({ep,rank,tokens,bp,0,0},mode,topk,rows,warmup,iterations,
                                           samples,times,result,words);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"Notify benchmark failed: %s\n",e.what());
        return -1;
    }
}
