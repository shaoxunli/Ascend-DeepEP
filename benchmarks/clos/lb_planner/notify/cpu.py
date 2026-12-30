"""Build exact peer publications from complete source routes, independently of NPU code."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from workloads import EXPERTS, ALIGN, reference
from pipeline import TOKENS, K, CORES, make_batch, golden

MAX_EP = 512


def assigned(plan, totals, ep):
    home = EXPERTS // ep
    left = np.asarray(totals, dtype=np.int64).copy()
    moved = np.zeros(EXPERTS, dtype=np.int64)
    ranges = {}
    raw = np.zeros((ep, home + 1), np.int64)
    for d, e in enumerate(plan.output[:ep]):
        if e < 0:
            continue
        n = min(int(left[e]), plan.output[ep+d]*ALIGN)
        if n <= 0:
            raise ValueError("invalid empty replica")
        raw[d, home] = n
        ranges.setdefault(e, []).append((int(moved[e]), int(moved[e])+n, d*(home+1)+home))
        left[e] -= n
        moved[e] += n
    raw[:, :home] = left.reshape(ep, home)
    if raw.sum() != sum(totals) or np.any(raw < 0):
        raise AssertionError("lost expert hits")
    return ranges, raw


def rewrite(ids, ep, through, ranges):
    # Stable logical-expert order comes from the flat token-major input.
    home = EXPERTS // ep
    result = np.where(ids < 0, -1, ids + ids // home).ravel()
    for e, transfers in ranges.items():
        indices = np.flatnonzero(ids == e)
        for lo, hi, slot in transfers:
            left, right = max(0,lo-int(through[e])), max(0,hi-int(through[e]))
            result[indices[left:right]] = slot
    return result.reshape(ids.shape)


def channels(mask):
    length = (len(mask)+CORES-1)//CORES
    padded = np.zeros((CORES*length, *mask.shape[1:]), dtype=np.int32)
    padded[:len(mask)] = mask
    return np.cumsum(padded.reshape(CORES, length, *mask.shape[1:]).sum(axis=1), axis=0,
                     dtype=np.int32).T.copy()


def make_case(ep, name, index, counts, bp=100, short=None, choose=None):
    rank, topk, table = make_batch(ep, name, index, counts)
    if short is not None:
        # Boundary cases include partially or fully masked rows, uneven channels and zero senders.
        rank = ep-1
        topk = topk[:short].copy()
        topk[::3, 1:4] = -1
        topk[::11] = -1
        table[:] = 0
        table[rank] = np.bincount(topk[topk>=0], minlength=EXPERTS)
        counts = table.sum(0).tolist()
    return _case(ep, name, index, rank, topk, table, counts, bp, choose == "replica" and short is None)


def split_case(ep, num_split):
    """Cross num_split independent replica boundaries in one partial AIV tile."""
    if not 1 <= num_split <= K:
        raise ValueError("one distinct expert per TopK slot at most")
    rank = ep - 1
    topk = np.full((TOKENS - 1, K), -1, dtype=np.int64)
    # Keep the target at one block. Stagger the new cases so different
    # experts in the same warp need different prefixes at the same token.
    hits = min(30, ep // num_split) * ALIGN - 1
    for j in range(num_split):
        rows = np.arange(hits) + (13 * j if num_split > 2 else 0)
        topk[rows, (rows + j) % K] = j * (EXPERTS // ep)
    table = np.zeros((ep, EXPERTS), dtype=np.int32)
    table[rank] = np.bincount(topk[topk >= 0], minlength=EXPERTS)
    return _case(ep, "split", num_split, rank, topk, table, table[rank].tolist(), 100, False)


def wide_split_case(ep):
    """Put two hits of each of ep/2 experts on opposite sides of the same quota."""
    experts = np.arange(ep//2) * (EXPERTS//ep)
    topk = np.full((TOKENS, K), -1, dtype=np.int64)
    # The first 127 hits precede the test tile, then each expert crosses
    # from the replica to the primary within that tile. No repeated token IDs.
    tile = TOKENS//CORES * K
    prefix = np.tile(experts, ALIGN-1)
    start = ((len(prefix)+tile-1)//tile)*tile
    topk.flat[:len(prefix)] = prefix
    topk.flat[start:start+2*len(experts)] = np.tile(experts, 2)
    table = np.zeros((ep, EXPERTS), dtype=np.int32)
    table[-1,experts] = ALIGN+1
    return _case(ep, "wide_split", len(experts), ep-1, topk, table, table[-1].tolist(), 100, False)


def repeated_slot_case(ep):
    """Exercise the owner lookup beyond the three cached aligned blocks."""
    topk = np.full((TOKENS, K), -1, dtype=np.int64)
    topk[:TOKENS//CORES] = 0
    table = np.zeros((ep, EXPERTS), dtype=np.int32)
    table[-1,0] = TOKENS//CORES*K
    return _case(ep, "repeated_slot", 0, ep-1, topk, table, table[-1].tolist(), 100, False)


def _case(ep, name, index, rank, topk, table, counts, bp, select_replica):
    rng = np.random.default_rng(4997 + index + 17*ep)
    plan = reference(counts, ep, bp)
    if select_replica and plan.cut:
        rank = next(d for d,e in enumerate(plan.output[:ep]) if e >= 0)
        perm = rng.permutation(EXPERTS)
        topk = np.repeat(perm, table[rank,perm]).reshape(K,TOKENS).T.copy().astype(np.int64)
        rng.shuffle(topk,axis=0)
    ranges, physical_counts = assigned(plan, counts, ep)
    home = EXPERTS//ep
    # Remote sources only need the inbound column for this receiver on the new path.
    affected = {e:v for e,v in ranges.items()
                if e//home == rank or any(slot//(home+1) == rank for _,_,slot in v)}
    peers = np.zeros((ep,EXPERTS+MAX_EP+CORES), np.int32)
    peers[:,:EXPERTS] = table
    physical_peers = peers.copy()
    prefix = np.zeros(EXPERTS, dtype=np.int64)
    for source in range(ep):
        if source == rank:
            ids = topk
            actual = rewrite(ids,ep,prefix,ranges)
        elif table[source].sum() == 0:
            continue
        else:
            perm = rng.permutation(EXPERTS)
            ids = np.repeat(perm,table[source,perm]).reshape(K,TOKENS).T
        dest = ids//home
        # Sort within tokens and count distinct token/rank pairs.
        ordered = np.sort(dest,axis=1)
        unique = np.ones_like(ordered,dtype=bool)
        unique[:,1:] = ordered[:,1:] != ordered[:,:-1]
        peers[source,EXPERTS:EXPERTS+ep] = np.bincount(
            ordered[unique & (ordered>=0)], minlength=ep)
        mask = dest == rank
        peers[source,-CORES:] = channels(mask.any(1))
        for e, splits in affected.items():
            ii,jj = np.nonzero(ids==e)
            for lo,hi,slot in splits:
                sl = slice(max(0,lo-int(prefix[e])),max(0,hi-int(prefix[e])))
                mask[ii[sl],jj[sl]] = slot//(home+1) == rank
        physical_peers[source,-CORES:] = channels(mask.any(1))
        prefix += table[source]
    assert np.array_equal(prefix, counts)
    stats = golden(topk,table,rank)
    blocks = sum((n+ALIGN-1)//ALIGN for n in counts)
    triggered = int(plan.initial_peak>plan.initial_target)
    status = [plan.initial_target,blocks,plan.initial_peak,triggered,0,0,0,0]
    original = np.asarray(counts).reshape(ep,home)[rank]
    return dict(ep=ep,name=name,index=index,rank=rank,tokens=len(topk),bp=bp,triggered=triggered,
                rounds=len(plan.records),replicas=plan.cut,topk=np.ascontiguousarray(topk),
                plan=np.asarray(plan.output+status),stats=stats,physical=actual,
                peers=(peers,physical_peers),experts=(original,physical_counts[rank]))


def expected(case, lb):
    ep, rank = case["ep"], case["rank"]
    ids = case["physical" if lb else "topk"]
    peers = case["peers"][lb]
    experts = case["experts"][lb]
    mask = np.zeros((len(ids),ep), dtype=np.uint8)
    tokens, slots = np.nonzero(ids >= 0)
    mask[tokens,ids[tokens,slots]//len(experts)] = 1
    send = channels(mask)
    received = peers[:,-CORES:]
    assert np.array_equal(send[rank], received[rank])
    inclusive = np.cumsum(received[:,-1])
    length = (len(ids)+CORES-1)//CORES
    stride = (length+7)//8*8
    head = np.full(mask.shape,-1,np.int32)
    lists = np.full((ep,CORES,stride),-1,np.int32)
    for c in range(CORES):
        first = c*length
        tile = mask[first:first+length]
        local,dest = np.nonzero(tile)
        order = tile.cumsum(0)[local,dest]-1
        head[first+local,dest] = order
        lists[dest,c,order] = first+local
    result = dict(total=inclusive[-1:], experts=experts, aligned=np.cumsum((experts+ALIGN-1)//ALIGN*ALIGN),
                  packed=np.r_[inclusive[-1],experts]+1, inclusive=inclusive, send_counts=send[:,-1],
                  send=send, recv=np.column_stack((np.zeros(ep),received[:,:-1])).astype(np.int32),
                  mask=mask,head=head,lists=lists)
    if lb:
        result.update(starts=np.r_[0,inclusive[:-1]],stats=case["stats"],plan=case["plan"],
                      physical=case["physical"])
    else:
        ranks = peers[:,EXPERTS:EXPERTS+ep]
        assert np.array_equal(ranks[:,rank], received[:,-1])
        result.update(matrix=np.cumsum(ranks,axis=0))
    return {k:np.asarray(v,dtype=np.int64 if k=="physical" else np.uint8 if k=="mask" else np.int32)
            for k,v in result.items()}


def verify(outputs, buf):
    start = 0
    for k,ref in outputs.items():
        n = ref.nbytes//4
        value = buf[start:start+n].view(ref.dtype).reshape(ref.shape)
        diff = value != ref
        if k == "lists":
            diff &= ref != -1
        if diff.any():
            ix = np.unravel_index(diff.argmax(),ref.shape)
            raise AssertionError(f"{k}: {diff.sum()} mismatches, first {ix}, got {value[ix]}, expected {ref[ix]}")
        start += n
    assert start == buf.size
