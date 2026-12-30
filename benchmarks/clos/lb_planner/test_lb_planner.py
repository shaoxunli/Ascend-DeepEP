"""Host-only checks. Run from this directory with python3 -B -m unittest."""

import csv
import tempfile
import unittest
from pathlib import Path

from bench import STATS, check_output, check_trace
from profile_tasks import attach_durations
from workloads import EPS, EXPERTS, edges, reference, synthetic, validate


class PlannerChecks(unittest.TestCase):
    def test_prefix_and_targets(self):
        for ep in EPS:
            cases = {name: counts for name, _, counts in edges(ep)}
            self.assertEqual(reference(cases["empty"], ep, 100).output, [-1] * ep + [0] * ep)
            self.assertFalse(reference(cases["balanced"], ep, 0).records)
            plan = reference(cases["rollback"], ep, 100)
            self.assertEqual((plan.initial_target, plan.target), (3, 4))
            self.assertEqual((plan.records, plan.cut), ([(ep * 3 // 4, 4, 0, 2)], 0))
        self.assertEqual(reference(cases["partial"], 512, 100).raises, 30)
        plan = reference(cases["single_hot"], 512, 0)
        self.assertEqual((plan.cut, plan.peak), (511, 512))

    def test_donor_to_receiver(self):
        for ep in EPS:
            with self.subTest(ep=ep):
                counts = next(x for name, _, x in edges(ep) if name == "donor_to_receiver")
                plan = reference(counts, ep, 0)
                self.assertEqual((plan.initial_target, plan.target, plan.cut, plan.peak), (10, 11, 7, 11))
                home = EXPERTS // ep
                self.assertEqual(plan.records[:4], [
                    (0, 14, (ep - 5) * home, 7),
                    (1, 14, (ep - 4) * home, 7),
                    (ep - 5, 14, (ep - 3) * home, 4),
                    (ep - 4, 14, (ep - 2) * home, 4),
                ])

    def test_exact_surplus_requires_enough_capacity(self):
        for ep in (64, 128, 256):
            cases = {name: counts for name, _, counts in edges(ep)}
            for name, take in (("capacity_full", 10), ("capacity_partial", 9)):
                with self.subTest(ep=ep, workload=name):
                    plan = reference(cases[name], ep, 100)
                    self.assertEqual(plan.initial_target, 10)
                    self.assertEqual(plan.records[0], (2, 18, EXPERTS // ep, take))

    def test_two_expert_tie(self):
        counts = next(x for name, _, x in edges(512) if name == "expert_tie")
        plan = reference(counts, 512, 0)
        self.assertEqual(plan.records, [(3, 26, 1, 8), (2, 18, 0, 5), (1, 13, 1, 3)])
        self.assertEqual((plan.cut, plan.peak), (3, 10))

    def test_deterministic_mixed_and_mild(self):
        for k in range(4):
            name, _, counts = next(synthetic(512, k, 1))
            self.assertEqual(sum(counts), 512 * 8192 * 8)
            if name == "mild":
                plan = reference(counts, 512, 100)
                self.assertEqual((len(plan.records), plan.cut, plan.peak), (264, 264, 519))

    def test_validation_and_injected_error(self):
        for counts in ([-1] * 1024, [1.1] * 1024, [0] * 1023, [131072] * 1024):
            with self.assertRaises(ValueError):
                validate(counts)
        plan = reference([0] * 1024, 512, 100)
        words = plan.output + [0] * 1024 + [-1] * 512 + [0] * 512 + [0] * len(STATS)
        check_trace(words, plan, 512)
        words[1024] = 1
        with self.assertRaisesRegex(ValueError, "trial dst=0"):
            check_trace(words, plan, 512)
        words[512] = 1
        with self.assertRaisesRegex(ValueError, "replica_blocks"):
            check_output(words[:1024], plan, "corrupted")

    def test_msprof_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with (path / "op_summary_1.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Op Name", "Task Start Time(us)", "Task Duration(us)"])
                for t, d in enumerate([99, 10, 12, 11, 13, 100]):
                    kind = "trace" if t == 5 else "plan"
                    writer.writerow([f"clos_lb_{kind}_512", t * 100, d])
            rows = [{"ep": 512}]
            attach_durations(rows, path, 1, 2, 2)
            self.assertEqual(rows[0]["kernel_us"], 11.5)
            with self.assertRaises(ValueError):
                attach_durations(rows, path, 0, 2, 2)
            with self.assertRaises(ValueError):
                attach_durations([{"ep": 256}], path, 1, 2, 2)


if __name__ == "__main__":
    unittest.main()
