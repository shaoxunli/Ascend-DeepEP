#include "kernels/lb/notify.cpp"

namespace lb {
extern "C" int lb_prepare_enqueue(void* stream, Params p, const int64_t* topk, Work* w, Publication* sym)
{
    if (!valid(p) || p.ep == 8 || !stream || !topk || !w || !sym || (uintptr_t(sym) % 512) ||
        (uintptr_t(w) % 512) || (uintptr_t(topk) % 32)) return -1;
    prepare(stream, p, topk, sym, {uintptr_t(w->stats), uintptr_t(w->gathered), uintptr_t(w->plan),
        uintptr_t(w->physical), uintptr_t(w->mask), uintptr_t(w->result.experts)});
    return 0;
}

extern "C" int lb_notify_from_plan_enqueue(void* stream, Params p, Work* w, Publication* sym, int32_t* host_counts)
{
    if (!valid(p) || p.ep == 8 || !stream || !w || !sym || (uintptr_t(sym) % 512) ||
        (uintptr_t(w) % 512) || (uintptr_t(host_counts) % 32)) return -1;
    auto& o = w->result;
    notify(stream, p, sym, {uintptr_t(w->mask), uintptr_t(o.experts), uintptr_t(w->partial), uintptr_t(w->incoming),
        uintptr_t(o.list), uintptr_t(o.head), uintptr_t(o.send), uintptr_t(o.recv), uintptr_t(o.inclusive),
        uintptr_t(o.total), 0, 0, uintptr_t(o.aligned), kAlign, uintptr_t(o.starts), uintptr_t(o.send_counts)},
        host_counts ? host_counts : o.packed);
    return 0;
}

extern "C" int lb_notify_enqueue(void* stream, Params p, const int64_t* topk, Work* w,
                                 Publication* sym, int32_t* host_counts)
{
    if (uintptr_t(host_counts) % 32) return -1;
    int status = lb_prepare_enqueue(stream, p, topk, w, sym);
    if (status) return status;
    return lb_notify_from_plan_enqueue(stream, p, w, sym, host_counts);
}
} // namespace lb
