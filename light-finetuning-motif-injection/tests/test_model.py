"""Opt-in model test. Requires the model extra, checkpoint access and disk space."""

import os
import tempfile
import unittest
from pathlib import Path

from dnabert2_motif.cli import main
from dnabert2_motif.files import records, verify
from dnabert2_motif.motifs import panel_key, read_motifs
from examples.make_toy import make


@unittest.skipUnless(
    os.environ.get("DNABERT2_TEST_MODEL") == "1", "Set DNABERT2_TEST_MODEL=1 to use the 117M model"
)
class TestModel(unittest.TestCase):
    def test_real_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "inputs"
            out = root / "example"
            make(src)
            main(
                [
                    "run",
                    "--group-a",
                    str(src / "group_a.bed"),
                    "--group-b",
                    str(src / "group_b.bed"),
                    "--reference",
                    str(src / "toy.fa"),
                    "--genome-build",
                    "toy1",
                    "--per-class",
                    "8",
                    "--test-per-class",
                    "4",
                    "--dev-per-class",
                    "4",
                    "--out",
                    str(out),
                    "--baselines",
                    "--motif",
                    "one=GCAA",
                    "--motif",
                    "two=TCTC",
                    "--device",
                    "cpu",
                ]
            )
            result = out / "results" / "rep_001"
            info = verify(result / "fit")
            self.assertEqual(info["settings"]["epochs"], 1)
            self.assertEqual(len(info["training"]["history"]), 1)
            self.assertEqual(info["training"]["selected_epoch"], 1)
            self.assertGreater(info["training"]["history"][0]["nonzero_lr_updates"], 0)
            self.assertEqual(len(list(records(result / "fit" / "metrics.tsv"))), 3)
            panel = read_motifs(None, 200, ["one=GCAA", "two=TCTC"])
            path = panel_key(panel)
            verify(out / "summary" / path)
            pairs = list(records(result / path / "paired.tsv.gz"))
            self.assertEqual(len(pairs), 8 * 2)
            # Re-open the saved checkpoint with a one-motif panel.
            motif = root / "single.tsv"
            motif.write_text("MotifSequence\tMotif\nGCAA\tprobe\n")
            main(["inject", "--out", str(out), "--motifs", str(motif), "--device", "cpu"])
            one = result / panel_key(read_motifs(motif, 200))
            self.assertLess(verify(one)["max_abs_rescore_difference"], 1e-6)
            expected = [r for r in pairs if r["motif"] == "one"]
            actual = list(records(one / "paired.tsv.gz"))
            self.assertEqual([r["id"] for r in expected], [r["id"] for r in actual])
            for a, b in zip(expected, actual, strict=True):
                self.assertAlmostEqual(float(a["p_a_after"]), float(b["p_a_after"]), places=6)
