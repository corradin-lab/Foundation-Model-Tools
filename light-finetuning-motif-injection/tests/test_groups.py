"""Contract tests for two arbitrary groups. No network or model is required."""

import gzip
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dnabert2_motif.cli import main, parser
from dnabert2_motif.files import load, records, verify
from dnabert2_motif.motifs import panel_key
from dnabert2_motif.prepare import Reference, candidates
from examples.make_toy import make


class Scorer:
    """Deterministic fixture to check score direction and test pairing."""

    fits = 0

    def __init__(self, cfg, seeds, device):
        self.runtime = {"hardware": "synthetic"}

    def encode(self, seqs):
        return seqs

    def fit(self, *args):
        type(self).fits += 1
        return {"selected_epoch": 1}

    def infer(self, seqs):
        return np.array([0.75 if s[0] == "A" else 0.25 for s in seqs])

    score = infer

    def save(self, path):
        path.write_bytes(b"synthetic")

    def restore(self, path):
        if path.read_bytes() != b"synthetic":
            raise ValueError("Wrong checkpoint")


class TestGroups(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "study"
        self.a = self.root / "left.fa.gz"
        self.b = self.root / "right.fa"
        self.options = [
            "--format",
            "fasta",
            "--group-a",
            str(self.a),
            "--group-b",
            str(self.b),
            "--name-a",
            "Left set",
            "--name-b",
            "Right set",
            "--width",
            "8",
            "--per-class",
            "2",
            "--dev-per-class",
            "1",
            "--test-per-class",
            "2",
            "--replicates",
            "2",
            "--out",
            str(self.out),
        ]
        with gzip.open(self.a, "wt") as f:
            for i, tail in enumerate(("AAA", "AAC", "ACA", "AGA", "CAA", "CAG", "CCC", "CGC")):
                f.write(f">record_{i}\nNAAAAA{tail}N\n")
            f.write(">short\nA\n>bad\nNNNNNNNN\n>conflict\nACGTACGA\n>rc\nTTTTTTTT\n")
        with self.b.open("w") as f:
            for i, tail in enumerate(("AAA", "AAC", "ACA", "AGA", "CAA", "CAG", "CCC", "CGC")):
                f.write(f">record_{i}\nccccC\n{tail}\n")
            f.write(">ambiguous_label\nTCGTACGT\n")

    def test_bed_overlap_is_symmetric(self):
        src = self.root / "toy"
        make(src)
        a, b = src / "group_a.bed", src / "group_b.bed"
        a.write_text("chrToy 500 600\nchrToy 1300 1400\nchrToy 3000 4200\n")
        b.write_text("chrToy 630 730\nchrToy 1700 1800\nchrToy 4199 4500\n")
        args = parser().parse_args(
            [
                "prepare",
                "--out",
                str(self.out),
                "--group-a",
                str(a),
                "--group-b",
                str(b),
                "--genome-build",
                "toy1",
            ]
        )
        with (src / "toy.fa").open("rb") as fh:
            groups, counts, _ = candidates(args, Reference(fh))
        for label in (0, 1):
            self.assertEqual(counts[str(label)]["cross_group_overlap"], 2)
            self.assertEqual([r.line for r in groups[label]], [2])

    def test_fasta(self):
        with redirect_stdout(io.StringIO()):
            main(["prepare", *self.options])
        data = self.out / "data"
        meta = verify(data)
        self.assertEqual(meta["qc"]["1"]["usable"], 8)
        self.assertEqual(meta["qc"]["1"]["center_cropped"], 8)
        self.assertEqual(meta["qc"]["1"]["short_sequence"], 1)
        self.assertEqual(meta["qc"]["1"]["ambiguous_sequence"], 1)
        self.assertEqual(meta["qc"]["1"]["duplicate_or_rc"], 1)
        for label in ("1", "0"):
            self.assertEqual(meta["qc"][label]["conflicting_label"], 1)
        rows = list(records(data / "test.csv"))
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertEqual(len(r["sequence"]), 8)
            self.assertTrue(r["sequence"].startswith("AAAAA" if r["label"] == "1" else "CCCCC"))

    def test_invalid_options(self):
        for extra in [
            ["--name-a", "right set"],
            ["--reference", "unexpected"],
            ["--group-b", str(self.a)],
            ["--motif", "example=NN"],
        ]:
            with (
                self.subTest(extra=extra),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                main(["run", *self.options, *extra])
            self.assertFalse(self.out.exists())

    @patch("dnabert2_motif.workflow.Classifier", Scorer)
    def test_classify_then_edit(self):
        Scorer.fits = 0
        with redirect_stdout(io.StringIO()):
            main(["run", *self.options])
            inject = [
                "inject",
                "--out",
                str(self.out),
                "--motif",
                "test=A",
                "--motif-position",
                "0",
            ]
            main(inject)
            main(inject)
        self.assertEqual(Scorer.fits, 2)
        key = panel_key({"test": "A"}, 0)
        summary = self.out / "summary" / key
        verify(summary)
        verify(self.out / "summary/classification")
        html = (summary / "report.html").read_text()
        self.assertEqual(html.count("data:image/png;base64,"), 3)
        self.assertIn("Left set", html)
        self.assertIn("Paired motif injection", html)
        self.assertIn("-0.5000", html)
        self.assertNotIn(
            "Paired motif injection", (self.out / "summary/classification/report.html").read_text()
        )
        fit = self.out / "results/rep_001/fit"
        old = load(fit / "eval_results.json")
        self.assertEqual(old["eval_f1"], 1)
        self.assertEqual(old["eval_matthews_correlation"], 1)
        rec = next(records(summary / "ensemble_benchmark.tsv"))
        self.assertEqual(
            (rec["n_runs"], rec["group_a"], rec["group_b"]), ("2", "Left set", "Right set")
        )
        self.assertEqual(float(rec["auroc"]), 1)
        self.assertEqual(rec["n"], "4")
        effect = {r["group"]: r for r in records(summary / "motif_by_group.tsv")}
        self.assertEqual(float(effect["Left set"]["mean_delta_p_a"]), 0)
        self.assertEqual(float(effect["Right set"]["mean_delta_p_a"]), 0.5)
        change = next(records(summary / "motif_discrimination.tsv"))
        self.assertEqual(float(change["delta_auroc"]), -0.5)
        self.assertEqual(float(change["delta_accuracy"]), -0.5)
        flips = next(records(summary / "motif_flip_summary.tsv"))
        self.assertEqual(float(flips["rate_0_to_1"]), 1)
        self.assertEqual(float(flips["rate_1_to_0"]), 0)
        self.assertEqual(len(list(records(fit.parent / key / "paired.tsv.gz"))), 4)
        legacy = list(records(fit.parent / key / "motif_results.csv"))
        self.assertEqual(
            [r["TrueLabel"] for r in legacy], [r["PredictedLabel_Original"] for r in legacy]
        )
        self.assertTrue(all(row["PredictedLabel_Modified_A"] == "1" for row in legacy))
        for stem in ("heldout_curves", "motif_flips", "motif_effects"):
            for ext in ("pdf", "png", "svg"):
                self.assertTrue((summary / f"{stem}.{ext}").is_file())
