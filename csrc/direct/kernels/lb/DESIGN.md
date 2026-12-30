# CLOS LB ownership

Each Buffer reserves a 512-byte aligned SHMEM publication after the existing
UDMA output slots. It contains 1024 int32 logical counts at byte 0, then
512 x 32 int32 channel endpoints at byte 4096. A separate contiguous int32
table of destination bases follows the publication. Each destination writes
its own index on each peer before releasing the dispatch epoch. Begin gates
all consumers. No mailbox or scratch address survives in an EPHandle.

On one ordered communication stream, all 32 AIVs join the histogram sync,
even for zero rows. Each reads a disjoint subset of sources. One AIV plans.
Route AIVs own disjoint token ranges. EP8 masks use a bounded byte tail.
Each Notify AIV owns one channel of the list and head, then a disjoint group
of destination rows after local completion. All 32 participate in the channel
sync. The next ordered collective protects reuse of the previous publication.
After a local join AIV 0 publishes counts. A receiver owns its inclusive
source prefix. One sender writes only its source interval, subdivided by
channel and the stable local ordinal. Self copies use the same partition.
Combine reads only its own source prefix.

Stats scratch has 35 x 1024 int32 cells and ep_size x 1024 gathered cells.
Notify uses 32 x ep_size partials and ep_size incoming counts. Returned
metadata is allocated separately on the caller or communication stream.
The planner uses Words x 4 bytes of UB. Route IDs occupy bytes 0..32767,
followed by End x 4 bytes of scratch, cleared after the ballot before mask
scatter. A wide EP8 tile has 128 groups x at most 8 splits, within the same
space as 64 groups x 512 splits. Notify uses [0,65536) for counts/plan and
the region starting at 65536 for DMA tiles after BuildDispatchPlan returns.
The largest histogram read is 16 x 4096 bytes. The receive prefix tile is
at most 16 x 40 int32. All DMA segments in UB start at 32-byte boundaries.
MTE2_V and V_MTE3 order reads and stores, MTE3_S drains the stores before
the next phase. No additional per-queue UB is reserved for LB.
