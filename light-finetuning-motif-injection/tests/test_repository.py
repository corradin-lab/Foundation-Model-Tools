"""Opt-in contract check using the three scripts in the repository root."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dnabert2_motif.evaluation import repository_metrics
from dnabert2_motif.files import records, table, write_json
from dnabert2_motif.motifs import flip_counts, substitute


@unittest.skipUnless(
    os.getenv("DNABERT2_TEST_REPO") == "1", "Set DNABERT2_TEST_REPO=1 inside Foundation-Model-Tools"
)
class TestRepository(unittest.TestCase):
    def test_repo_contracts(self):
        root = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location("legacy", root / "run_motif_injection.py")
        legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy)
        for pos in (None, 0, 2):
            self.assertEqual(
                substitute("CTCTTTCA", "ACG", pos), legacy.inject_motif("CTCTTTCA", "ACG", pos)
            )
        before = np.array([0.1, 0.2, 0.3, 0.81])
        after = np.array([0.8, 0.3, 0.9, 0.11])
        a = flip_counts(before, after)
        b = legacy.compute_flip_stats(
            (before > 0.5).astype(int).tolist(), (after > 0.5).astype(int).tolist(), "ACG"
        )
        self.assertEqual(a["rate_1_to_0"], b["FlipRate_1_to_0"])
        self.assertEqual(a["rate_0_to_1"], b["FlipRate_0_to_1"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)

            def call(script, *args):
                subprocess.run([sys.executable, root / script, *args], check=True, cwd=tmp)

            labels = [0, 0, 1, 1]
            metrics = repository_metrics(labels, before, 1.0)
            write_json(tmp / "eval_results.json", metrics)
            call(
                "log_eval_results.py",
                "--json_path",
                "eval_results.json",
                "--csv_path",
                "log.csv",
                "--run_name",
                "checked",
            )
            row = next(records(tmp / "log.csv"))
            self.assertEqual(row["run_name"], "checked")
            self.assertEqual(float(row["eval_accuracy"]), metrics["eval_accuracy"])
            for split, seqs in (
                ("train", ["CCCCTT", "CTCTGG", "AGGGGA", "TTTAAA"]),
                ("test", ["CCATTC", "TGTCTT", "AAATGA", "TAAGAA"]),
            ):
                table(tmp / (split + ".csv"), ["sequence", "label"], zip(seqs, labels, strict=True))
            call(
                "run_logistic_baseline.py",
                "--train_csv",
                "train.csv",
                "--test_csv",
                "test.csv",
                "--dnabert_results",
                "eval_results.json",
                "--output_csv",
                "compare.csv",
                "--kmers",
                "4",
            )
            rows = list(records(tmp / "compare.csv"))
            comparison = next(r for r in rows if "DNABERT" in r["model"])
            self.assertEqual(float(comparison["accuracy"]), metrics["eval_accuracy"])
            self.assertAlmostEqual(float(comparison["f1_macro"]), metrics["eval_f1"], places=4)
