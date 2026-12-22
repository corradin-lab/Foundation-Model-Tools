"""Offline tests on generated reference data. No model download or GPU."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, average_precision_score, roc_auc_score

from dnabert2_motif.cli import parser
from dnabert2_motif.files import records, sha, verify
from dnabert2_motif.model import schedule
from dnabert2_motif.motifs import flip_counts, read_motifs, substitute
from dnabert2_motif.prepare import Intervals, Reference, Window, candidates, draw, plan, prepare
from dnabert2_motif.report import curves, stats
from dnabert2_motif.workflow import settings, split
from examples.make_toy import make


class TestData(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        src = self.root / "toy"
        make(src)
        self.args = parser().parse_args(
            [
                "prepare",
                "--group-a",
                str(src / "group_a.bed"),
                "--group-b",
                str(src / "group_b.bed"),
                "--reference",
                str(src / "toy.fa"),
                "--genome-build",
                "toy1",
                "--out",
                str(self.root / "a"),
                "--per-class",
                "8",
                "--dev-per-class",
                "4",
                "--test-per-class",
                "4",
                "--replicates",
                "2",
            ]
        )

    def test_replay_balanced_and_separate(self):
        args = self.args
        for folder in ("a", "b"):
            args.out = self.root / folder
            with redirect_stdout(io.StringIO()):
                prepare(args)
        root = args.out / "data"
        meta = verify(root)
        self.assertEqual(sha(root / "manifest.json"), sha(self.root / "a/data/manifest.json"))
        test, dev = [split(root, name, meta) for name in ("test", "dev")]
        self.assertEqual((sum(test.y), len(test.ids)), (4, 8))
        self.assertFalse(set(test.ids) & set(dev.ids))
        self.assertFalse(any(Intervals(test.spans).intersects(*s) for s in dev.spans))
        guard = Intervals(test.spans + dev.spans)
        draws = []
        for tag in ("rep_001", "rep_002"):
            train = split(root, tag + "/train", meta)
            draws.append(set(train.ids))
            self.assertEqual((len(train.ids), sum(train.y)), (16, 8))
            self.assertFalse(any(guard.intersects(*s) for s in train.spans))
            self.assertTrue(all(len(s) == 200 for s in train.seqs))
            self.assertFalse(set(train.ids) & set(test.ids + dev.ids))
            for row in records(root / tag / "train.regions.tsv.gz"):
                mid = (int(row["source_start"]) + int(row["source_end"])) // 2
                self.assertEqual((int(row["start"]), int(row["end"])), (mid - 100, mid + 100))
            self.assertEqual(sha(root / "dev.csv"), sha(root / tag / "dev.csv"))
            self.assertEqual(sha(root / "test.csv"), sha(root / tag / "test.csv"))
        self.assertNotEqual(*draws)
        (root / "rep_001/train.csv").write_text("bad")
        with self.assertRaisesRegex(ValueError, "Modified input"):
            split(root, "rep_001/train", meta)

    def test_invalid_assembly_and_reference(self):
        args = self.args
        with redirect_stdout(io.StringIO()):
            args.reference_sha256 = "0" * 64
            with self.assertRaisesRegex(ValueError, "reference-sha256"):
                prepare(args)
            args.reference_sha256 = None
            args.genome_build = "different"
            with self.assertRaisesRegex(ValueError, "declares"):
                prepare(args)
        self.assertFalse((args.out / "data").exists())

    def test_read_qc(self):
        args = self.args
        args.width = 4
        args.group_a.write_text("1 0 4\nchr1 0 4\nchr1 4 8\nchr1 8 12\nchr1 12 16\n")
        args.group_b.write_text("1 16 20\n1 20 24\n2 7 11\n1 1 1\n1 x x\n1 23 24\n")
        # First two windows are reverse complements. ATTT has a negative copy.
        ref = Reference(io.BytesIO(b">chr1 example\r\naaccgg\r\nttNNNN\r\nATTTAT\r\nTTACGT"))
        self.assertEqual(ref.fetch("chr1", 3, 9), "CGGTTN")
        groups, counts, rejects = candidates(args, ref)
        self.assertEqual([r.sequence for r in groups[1]], ["AACC"])
        self.assertEqual([r.sequence for r in groups[0]], ["ACGT"])
        self.assertEqual(counts["1"]["conflicting_label"], 1)
        self.assertEqual(counts["0"]["conflicting_label"], 1)
        self.assertEqual(
            {reason for _, _, reason in rejects},
            {
                "duplicate_window",
                "duplicate_or_rc",
                "ambiguous_sequence",
                "unknown_contig",
                "invalid_interval",
                "malformed",
                "boundary",
                "conflicting_label",
            },
        )

    def test_shortage_never_publishes_partial_draws(self):
        self.args.per_class = 10000
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "after filtering"):
            prepare(self.args)
        self.assertFalse((self.args.out / "data").exists())

    def test_overlap_boundary(self):
        def region(lo, label):
            return Window("c", lo, lo + 200, lo, lo + 200, 1, label, "", "")

        def pick(offset):
            groups = {0: [region(400, 0), region(600, 0)], 1: [region(0, 1), region(offset, 1)]}
            return draw(groups, 2, plan(17, "toy", 1), Intervals([]), "check")

        self.assertEqual(len(pick(200)), 4)
        with self.assertRaisesRegex(ValueError, "selected 1"):
            pick(199)
        # A long original interval blocks a holdout even when its center is far away.
        wide = Window("c", 500, 700, 0, 1200, 1, 1, "", "")
        self.assertTrue(Intervals([("c", 15, 25)]).intersects(*wide.span()))
        self.assertFalse(Intervals([("c", 0, 20)]).intersects("c", 20, 30))

    def test_motif_input(self):
        self.assertEqual(read_motifs(None, 200, ["toy=ttaa"]), {"toy": "TTAA"})
        self.assertEqual(read_motifs(Path("aacc,TTAA"), 200), {"AACC": "AACC", "TTAA": "TTAA"})
        path = self.root / "custom.tsv"
        path.write_text("Motif\tMotifSequence\nm\taaa\nm\tAAA\n")
        self.assertEqual(read_motifs(path, 4), {"m": "AAA"})
        path.write_text(path.read_text() + "m\tT\n")
        with self.assertRaises(ValueError):
            read_motifs(path, 4)


class TestMath(unittest.TestCase):
    def test_pilot_schedule(self):
        args = parser().parse_args(["train", "--out", "study"])
        self.assertEqual((args.epochs, settings(args)["schedule_epochs"]), (1, 30))
        self.assertEqual(schedule(1, 2500), (75000, 50))
        self.assertEqual(schedule(1, 1), (30, 0))
        args = parser().parse_args(["train", "--out", "study", "--max-epochs", "3"])
        self.assertEqual(settings(args)["epochs"], 3)
        self.assertEqual(schedule(3, 2500, 3), (7500, 50))
        with self.assertRaises(ValueError):
            schedule(3, 2500, 2)

    def test_center_and_flip_denominators(self):
        self.assertEqual(substitute("AAAAAAAA", "TGC"), "AATGCAAA")
        self.assertEqual(substitute("AAAAAAAA", "TGC", 5), "AAAAATGC")
        with self.assertRaises(ValueError):
            substitute("AAAA", "AAA", 2)
        a = np.array([0.1, 0.4, 0.5, 0.8])
        b = np.array([0.6, 0.4, 0.51, 0.3])
        f = flip_counts(a, b)
        self.assertEqual((f["n0"], f["n1"]), (3, 1))
        self.assertEqual((f["rate_0_to_1"], f["rate_1_to_0"]), (2 / 3, 1))
        self.assertIsNone(flip_counts(np.ones(4), b)["rate_0_to_1"])
        self.assertEqual(stats([None, "NA", 1]), (1, 1, None))

    def test_curve_areas_with_ties(self):
        labels = np.array([1, 0, 0, 1, 1, 0])
        for vals in ([1, 1, 1, 1, 1, 1], [1, 2, 3, 2, 0, 0], [5, 4, 6, 3, 1, 2]):
            scores = np.asarray(vals)
            roc, pr = curves(labels, scores)
            self.assertAlmostEqual(auc(*roc), roc_auc_score(labels, scores))
            self.assertAlmostEqual(pr[1][1:].mean(), average_precision_score(labels, scores))
