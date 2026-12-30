#pragma once
#ifndef LB_NOTIFY_REPLAY
#error "The local HBM peer emulator must never be present in a SHMEM build"
#endif
#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_sync_functions.h"
#include "peer_stride.h"

// Used only while compiling the two original translation units and the new
// kernels for one-device A/B. All callers have the source rank named 'rank'.
#define aclshmemx_instance_ctx_set(instance) ((void)(instance))
#define util_set_ffts_config(addr) ((void)(addr))
#define aclshmemx_sync_vec_all() AscendC::SyncAll<true>()
#define aclshmem_ptr(base, peer) ((base) + (int64_t(peer) - int64_t(rank)) * \
    (int64_t(lb::kReplayPeerBytes) / int64_t(sizeof(*(base)))))
