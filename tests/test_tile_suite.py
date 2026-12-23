"""Check tile timing controls without an FPGA."""
import unittest
from unittest.mock import patch

from scripts.tile_suite import report, trials


class TestTileSuite(unittest.TestCase):
    def test_measurements(self):
        run = ("FLINT_TILE id=64-5\nFLINT_BENCHMARK warmup=1 runs=10 inflight=1 "
               "batch_p50_ms=10 batch_p95_ms=11\n")
        plans = {"64-5": dict(rows=64, mask=5)}
        order = ["64-5"] * 2
        self.assertEqual(len(list(trials(run * 2, plans, order))), 2)
        for bad in ("", run.replace("64-5", "8-5"), run.replace("inflight=1", "inflight=2"),
                    run.replace("runs=10", "runs=5"), run.replace("p95_ms=11", "p95_ms=9")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                list(trials(run + bad, plans, order))

    def test_held_out_selection(self):
        # The first and third pairs help in training. The second and
        # fourth help on the unseen grid, which must not affect selection.
        samples = []
        for rows, best in ((64, 5), (8, 10)):
            for mask in range(16):
                for repeat in (0, 0.25):
                    samples.append(dict(rows=rows, mask=mask, ddr_bytes=100 - mask,
                                        p50_ms=10 + bin(mask ^ best).count("1") + repeat))
        with patch("builtins.print") as log:
            report(samples)
        train, held = [call.args[0] for call in log.call_args_list[-2:]]
        self.assertIn("rows=64 selected=5", train)
        self.assertIn("beats_controls=1", train)
        self.assertIn("rows=8 selected=5", held)
        self.assertIn("best=10 gap_ms=4.000", held)
        self.assertIn("beats_controls=0", held)
