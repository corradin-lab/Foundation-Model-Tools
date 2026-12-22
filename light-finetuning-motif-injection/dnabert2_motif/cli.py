"""Fine-tune DNABERT-2 for one epoch by default, then test motif injection on held-out DNA."""

import argparse
import math
from pathlib import Path

from . import __version__
from .prepare import prepare
from .workflow import execute, panel_for, settings


def positive(x):
    value = int(x)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def learning_rate(x):
    value = float(x)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive learning rate")
    return value


def parser():
    p = argparse.ArgumentParser(prog="dnabert2-motif", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("run", "Fine-tune, evaluate, inject supplied motifs and report paired changes"),
        ("prepare", "Export balanced sequence splits and freeze draws"),
        ("train", "Fit prepared draws and score motifs, resuming completed fits"),
        ("inject", "Score a motif panel using existing saved weights"),
        ("summarize", "Collect all completed replicates and draw plots on CPU"),
    ]:
        q = sub.add_parser(
            name,
            help=help_text,
            description=help_text,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        q.add_argument("--out", type=Path, required=True, help="Study directory")
        if name in ("run", "prepare"):
            g = q.add_argument_group("Input and split policy")
            g.add_argument(
                "--group-a",
                "--positive-bed",
                type=Path,
                required=True,
                help="Group A input, label 1",
            )
            g.add_argument(
                "--group-b",
                "--negative-bed",
                type=Path,
                required=True,
                help="Group B input, label 0",
            )
            g.add_argument("--name-a", default="Group A", help="Display name for class 1")
            g.add_argument("--name-b", default="Group B", help="Display name for class 0")
            g.add_argument(
                "--format", choices=("bed", "fasta"), default="bed", help="Format of both groups"
            )
            g.add_argument(
                "--reference",
                "--fasta",
                type=Path,
                help="Matching uncompressed reference FASTA for BED",
            )
            g.add_argument(
                "--genome-build",
                "--build",
                help="Assembly of both BEDs and FASTA, required for BED",
            )
            g.add_argument("--reference-sha256", help="Optional expected SHA-256 of the reference")
            g.add_argument("--study", default="comparison", help="Study ID used in seed derivation")
            g.add_argument(
                "--width", type=positive, default=200, help="Centered window length in bp"
            )
            g.add_argument(
                "--per-class", type=positive, default=10000, help="Training rows per label"
            )
            g.add_argument(
                "--test-per-class", type=positive, default=1000, help="Fixed test rows per label"
            )
            g.add_argument(
                "--dev-per-class",
                type=positive,
                default=150,
                help="Fixed validation rows per label",
            )
            g.add_argument(
                "--seed", type=int, default=3729, help="First model seed and base sampling seed"
            )
            g.add_argument(
                "--replicates", type=positive, default=1, help="Number of balanced draws"
            )
        if name in ("train", "inject"):
            q.add_argument(
                "--replicate", type=positive, help="One 1-based draw, skip aggregate summary"
            )
        if name in ("run", "train", "inject"):
            q.add_argument(
                "--device",
                choices=["auto", "cpu", "cuda"],
                default="auto",
                help="Auto selects CUDA when available",
            )
        if name in ("run", "train"):
            g = q.add_argument_group("Light fine-tuning")
            g.add_argument(
                "--epochs",
                "--max-epochs",
                type=positive,
                default=1,
                help="Maximum number of actual training epochs",
            )
            g.add_argument(
                "--schedule-epochs",
                type=positive,
                help="Linear LR horizon, defaults to max(30, epochs)",
            )
            g.add_argument(
                "--patience", type=positive, default=5, help="Unimproved validation epochs"
            )
            g.add_argument(
                "--learning-rate", type=learning_rate, default=1e-5, help="Peak AdamW LR"
            )
            g.add_argument("--batch-size", type=positive, default=8, help="Training batch")
            g.add_argument("--eval-batch-size", type=positive, default=16, help="Inference batch")
            g.add_argument(
                "--precision",
                choices=["auto", "fp16", "bf16", "fp32"],
                default="auto",
                help="Auto uses CUDA fp16 or CPU fp32",
            )
            g.add_argument(
                "--baselines",
                action="store_true",
                help="Add frozen DNABERT-2 and 4-mer logistic regression",
            )
        if name != "prepare":
            g = q.add_argument_group("Motif injection on held-out sequences")
            g.add_argument(
                "--motifs",
                type=Path,
                metavar="TSV_OR_DNA_LIST",
                help="MotifSequence and Motif TSV, or comma-separated DNA. Omit for classification only.",
            )
            g.add_argument(
                "--motif",
                action="append",
                metavar="NAME=DNA",
                help="Provide directly. Repeat for multiple motifs.",
            )
            g.add_argument(
                "--motif-position",
                "--motif_position",
                type=int,
                help="Zero-based substitution start, default centers each motif",
            )
            if name != "inject":
                g.add_argument("--skip-injection", action="store_true", help="Classification only")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.command in ("run", "prepare"):
            if args.format == "bed" and (not args.reference or not args.genome_build):
                raise ValueError("BED groups require both --reference and --genome-build")
            if args.format == "fasta" and (args.reference or args.reference_sha256):
                raise ValueError("Pre-extracted FASTA groups do not use a reference")
            if args.command == "run":
                settings(args)
                if not panel_for(args, args.width):
                    print(
                        "Classification only. Supply --motifs with run or use inject after training."
                    )
                if args.baselines and args.width < 4:
                    raise ValueError("4-mer baseline requires --width >= 4")
            prepare(args)
        if args.command != "prepare":
            execute(args)
    except (ValueError, OSError, ImportError, RuntimeError, KeyError) as exc:
        p.exit(1, f"dnabert2-motif: {exc}\n")
