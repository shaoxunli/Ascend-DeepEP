import unittest
from types import SimpleNamespace

import numpy as np

from cpu import (assigned, channels, expected, make_case, repeated_slot_case, rewrite,
                 split_case, verify, wide_split_case)
from pipeline import CORES, K, TOKENS, controls
from workloads import ALIGN, EXPERTS, synthetic


class NotifyChecks(unittest.TestCase):
    def test_single_and_multiple_splits_in_first_tile(self):
        for ep in (64, 128, 256, 512):
            for n in (1, 2, 3, 4, 5, 8):
                with self.subTest(ep=ep, num_split=n):
                    c = split_case(ep, n)
                    logical, physical = c["topk"][:255], c["physical"][:255]
                    np.testing.assert_array_equal(logical < 0, physical < 0)
                    for j in range(n):
                        e = j * (EXPERTS // ep)
                        slots = physical[logical == e]
                        self.assertEqual(len(slots), 255 - (13 * j if n > 2 else 0))
                        self.assertNotEqual(slots[127], slots[128])
                        self.assertTrue(np.all(slots[:128] == slots[0]))
                        self.assertTrue(np.all(slots[128:] == slots[-1]))

    def test_wide_split_one_row_per_donor(self):
        for ep in (64, 128, 256, 512):
            with self.subTest(ep=ep):
                case = wide_split_case(ep)
                home = EXPERTS//ep
                n = ep//2
                self.assertEqual(case["replicas"], n)
                # The first hit of every expert in the last nonempty tile
                # must go to a distinct replica, the second to its primary.
                logical = case["topk"].reshape(CORES, -1)
                block = np.flatnonzero(np.any(logical >= 0, axis=1))[-1]
                tile = case["physical"].reshape(CORES, -1)[block]
                self.assertEqual(np.unique(tile[:n]).size, n)
                np.testing.assert_array_equal(tile[:n] % (home+1), home)
                np.testing.assert_array_equal(tile[n:2*n], np.arange(n)*(home+1))
                self.assertTrue(np.all(tile[2*n:] == -1))

    def test_repeated_ids_span_many_blocks(self):
        for ep in (64, 128, 256, 512):
            with self.subTest(ep=ep):
                case = repeated_slot_case(ep)
                size = TOKENS//CORES*K
                slots = case["physical"].ravel()[:size].reshape(-1, ALIGN)
                self.assertGreater(len(slots), 3)
                self.assertEqual(np.unique(slots[:,0]).size, len(slots))
                self.assertTrue(np.all(slots == slots[:,:1]))
                self.assertEqual(slots[-1,0], 0)

    def test_split_order_clipped_last_block_and_cross_source(self):
        ep = 64
        counts = [0]*EXPERTS
        counts[7] = 201
        mapping = [-1]*ep + [0]*ep
        for d in (3, 63):
            mapping[d], mapping[d+ep] = 7, 1
        ranges, physical = assigned(SimpleNamespace(output=mapping),counts,ep)
        self.assertEqual((physical[0,7],physical[3,-1],physical[63,-1]),(0,128,73))
        prefix = np.zeros(EXPERTS,dtype=int)
        prefix[7] = 127
        ids = np.array([[7,-1,0,1],[3,7,8,9]],dtype=np.int64)
        dest = rewrite(ids,ep,prefix,ranges)
        self.assertEqual(dest[:, :2].tolist(),[[3*17+16,-1],[3,63*17+16]])

    def test_dedup_and_zero_channels(self):
        values = np.zeros((3,64),dtype=np.uint8)
        values[[0,2],3] = 1
        got = channels(values)
        self.assertEqual(got[3].tolist(),[1,1]+[2]*30)
        self.assertEqual(got[4].sum(),0)

    def test_no_migration_keeps_rank_layout(self):
        for name,index,counts in list(controls(64,1))[:2]:
            c = make_case(64,name,index,counts)
            a,b = expected(c,False),expected(c,True)
            for k in ("mask","total","recv","inclusive","send","head","lists"):
                np.testing.assert_array_equal(a[k],b[k])
            self.assertEqual(b["experts"][-1],0)

    def test_inbound_column_matches_all_source_rewrite(self):
        # Reconstruct every source independently, including the destination's
        # own row. Verify all inbound intervals without using the sparse oracle.
        ep = 64
        name,index,counts = next(synthetic(ep,1,1))
        c = make_case(ep,name,index,counts,choose="replica")
        plan = SimpleNamespace(output=c["plan"][:2*ep])
        ranges, _ = assigned(plan, counts,ep)
        rank = c["rank"]
        table = c["peers"][0][:,:EXPERTS]
        rng = np.random.default_rng(4997+index+17*ep)
        prefix = np.zeros(EXPERTS,dtype=np.int64)
        sources = np.zeros((ep,32),dtype=np.int64)
        # Same destination, same input permutations, a full physical rewrite.
        rng.permutation(EXPERTS)
        rng.shuffle(np.arange(c["tokens"]))
        for src in range(ep):
            if src == rank:
                ids = c["topk"]
            else:
                order = rng.permutation(EXPERTS)
                ids = np.repeat(order, table[src,order]).reshape(8,-1).T
            physical = rewrite(ids,ep,prefix,ranges)
            prefix += table[src]
            incoming = np.any(physical//17 == rank,axis=1)
            sources[src] = np.cumsum(incoming.reshape(32,-1).sum(1))
        np.testing.assert_array_equal(sources,c["peers"][1][:,-32:])
        out = expected(c, True)
        np.testing.assert_array_equal(out["starts"] + sources[:,-1],out["inclusive"])
        self.assertEqual(int(out["total"][0]),int(sources[:,-1].sum()))

    def test_detect_corrupt_receives(self):
        name,i,counts = next(controls(64,1))
        c = make_case(64,name,i,counts,short=31)
        out = expected(c,True)
        flat = np.concatenate([np.ascontiguousarray(v).ravel().view(np.int32) for v in out.values()])
        verify(out,flat)
        start = 0
        for key, ref in out.items():
            if key in ("physical","recv","starts","plan","head","total"):
                flat[start] ^= 1
                with self.assertRaisesRegex(AssertionError,key):
                    verify(out,flat)
                flat[start] ^= 1
            start += ref.nbytes//4

    def test_check_nonlocal_prefix_tiles_and_plan(self):
        # Cover every 32-column boundary and a second mask tile per AIV.
        ep = 512
        name,i,counts = next(controls(ep,1))
        c = make_case(ep,name,i,counts)
        out = expected(c,False)
        flat = np.concatenate([np.ascontiguousarray(v).ravel().view(np.int32) for v in out.values()])
        verify(out,flat)
        start = 0
        for key,ref in out.items():
            if key == "matrix":
                # Corrupt the last source's first entry in every tile.
                indices = (ep-1)*ep + np.arange(0,ep,32)
            elif key == "send":
                indices = [ref.size-1]
            elif key == "head":
                indices = [128*ep+31, 128*ep+32, ref.size-1]
            elif key == "lists":
                indices = [np.flatnonzero(ref.ravel() >= 128)[0]]
            else:
                indices = []
            for index in indices:
                flat[start+index] ^= 1
                with self.assertRaisesRegex(AssertionError,key):
                    verify(out,flat)
                flat[start+index] ^= 1
            start += ref.nbytes//4


if __name__ == "__main__":
    unittest.main()
