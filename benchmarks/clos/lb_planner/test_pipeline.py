import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from profile_tasks import attach_pipeline
from workloads import DISTRIBUTIONS, EPS, reference

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "numpy is only required for --pipeline")
class StatisticsChecks(unittest.TestCase):
    def test_gate_and_mixed_batches(self):
        from pipeline import controls, inputs
        for ep in EPS:
            plans = [reference(counts, ep, 100) for _, _, counts in controls(ep, 1)]
            self.assertEqual([(x.initial_peak, x.initial_target, x.cut) for x in plans],
                             [(512, 517, 0), (517, 517, 0), (518, 517, 1)])
            sequence = list(inputs(SimpleNamespace(workload="all", cases=3), ep))
            self.assertEqual(len(sequence), 18)
            for case in range(3):
                self.assertEqual(sorted(x[0] for x in sequence if x[1] == case),
                                 sorted([*DISTRIBUTIONS, "balanced", "at_limit"]))

    def test_topk_and_prefix(self):
        from pipeline import CORES, inputs, make_batch, golden, verify
        for ep in EPS:
            for name, index, counts in inputs(SimpleNamespace(workload="edge"), ep):
                rank, ids, table = make_batch(ep, name, index, counts)
                s = np.sort(ids, axis=1)
                self.assertFalse(np.any((s[:, 1:] == s[:, :-1]) & (s[:, 1:] >= 0)))
                oracle = golden(ids, table, rank)
                np.testing.assert_array_equal(oracle[CORES + 1], counts)
                for block in (0, 5, 17, CORES):
                    data = ids[:block * len(ids) // CORES]
                    np.testing.assert_array_equal(oracle[block], np.bincount(data[data >= 0], minlength=1024))
                bad = oracle.copy()
                bad[3, 20] += 1
                with self.assertRaisesRegex(ValueError, "1 mismatches"):
                    verify("injected", bad, oracle)

    def test_nonzero_source_offset(self):
        from pipeline import controls, make_batch, golden
        for name, i, counts in controls(64, 3):
            rank, ids, table = make_batch(64, name, i, counts)
            offsets = golden(ids, table, rank)[-1]
            self.assertEqual(rank, (0, 63, 32)[i])
            self.assertEqual(int(offsets.sum()), rank * 8192 * 8)

    def test_hot_topk_and_source_cuts(self):
        from pipeline import CORES, TOKENS, inputs, make_batch, golden
        for ep in EPS:
            hot = [x for x in inputs(SimpleNamespace(workload="edge"), ep) if x[0] == "hot_topk"]
            self.assertEqual([x[1] for x in hot], list(range(ep - 8, ep)))
            for name, i, counts in hot:
                rank, ids, table = make_batch(ep, name, i, counts)
                stats = golden(ids, table, rank)
                self.assertEqual(rank, i)
                active = np.flatnonzero(counts)
                self.assertEqual(len(active), 8)
                np.testing.assert_array_equal(stats[CORES, active], TOKENS)
                np.testing.assert_array_equal(stats[-1, active], rank * TOKENS)
                np.testing.assert_array_equal(stats[:CORES, active[-1]], np.arange(CORES) * (TOKENS // CORES))

    def test_pipeline_spans_and_wrong_order(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            with (path / "op_summary_test.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Op Name", "Task Start Time(us)", "Task Duration(us)"])
                for i in range(3):
                    for name, t, d in [("local", 0, 10), ("global", 11, 7), ("gated_64", 20, 100 if i == 0 else 4)]:
                        writer.writerow(["clos_lb_" + name, f"{1791234567890000+i*200+t}.031", d])
            rows = [{"ep": 64}]
            attach_pipeline(rows, path, 1, 2, 1)
            self.assertEqual((rows[0]["span_us"], rows[0]["kernel_sum_us"], rows[0]["gap_us"]), (24, 21, 3))
            with self.assertRaisesRegex(ValueError, "sequence"):
                attach_pipeline([{"ep": 128}], path, 1, 2, 1)
            with self.assertRaisesRegex(ValueError, "expected"):
                attach_pipeline(rows, path, 0, 2, 1)


if __name__ == "__main__":
    unittest.main()
