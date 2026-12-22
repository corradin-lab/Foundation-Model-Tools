"""Length-preserving edits paired with the original held-out sequences."""

import csv
import re

import numpy as np

from .evaluation import metrics
from .files import stamp, table


def read_motifs(path, width, inline=None):
    """Read a two-column motif TSV or repeated NAME=DNA arguments."""
    panel = {}

    def add(name, seq, context):
        name = (name or "").strip()
        seq = (seq or "").strip().upper()
        if (
            not name
            or not name.isprintable()
            or name[0] in "=+-@"
            or len(name) > 80
            or not re.fullmatch("[ACGT]+", seq)
            or len(seq) > width
        ):
            raise ValueError(
                f"Invalid motif at {context}. Use NAME and literal A/C/G/T bases that fit the window."
            )
        if name in panel and panel[name] != seq:
            raise ValueError(f"Two different sequences share motif name {name}")
        panel[name] = seq

    if path and inline:
        raise ValueError("Choose either --motifs FILE or repeated --motif NAME=DNA")
    if (
        path
        and re.fullmatch(r"[ACGTacgt]+(?:,\s*[ACGTacgt]+)*", str(path))
        and (len(str(path)) > 255 or not path.is_file())
    ):
        for i, literal in enumerate(str(path).split(","), 1):
            seq = literal.strip().upper()
            add(seq if len(seq) <= 80 else f"motif_{i}", seq, "--motifs")
    elif path:
        with path.open(encoding="utf-8-sig", newline="") as fp:
            reader = csv.DictReader(fp, delimiter="\t")
            fields = reader.fieldnames or []
            if len(fields) != 2 or set(fields) != {"Motif", "MotifSequence"}:
                raise ValueError(
                    "A two-column TSV with Motif and MotifSequence headers is required"
                )
            for row in reader:
                if None in row:
                    raise ValueError(f"Extra fields in {path} at line {reader.line_num}")
                add(row["Motif"], row["MotifSequence"], f"{path} line {reader.line_num}")
    for item in inline or ():
        name, _, seq = item.partition("=")
        add(name, seq, "--motif")
    if not panel:
        raise ValueError("Empty motif panel")
    return panel


def panel_key(panel, position=None):
    return "motifs_" + stamp([position, list(panel.items())])[:12] if panel else "classification"


def substitute(sequence, motif, position=None):
    start = (len(sequence) - len(motif)) // 2 if position is None else position
    if start < 0 or not motif or start + len(motif) > len(sequence):
        raise ValueError("Motif must fit in the window")
    return sequence[:start] + motif + sequence[start + len(motif) :]


def probabilities(x, n):
    p = np.asarray(x, dtype=float)
    if p.shape != (n,) or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Expected one finite probability in [0, 1] per row")
    return p


def flip_counts(before, after):
    # The original repository uses argmax. Exact ties go to class zero.
    pos, edited = before > 0.5, after > 0.5
    n0, n1 = int((~pos).sum()), int(pos.sum())
    up, down = int((~pos & edited).sum()), int((pos & ~edited).sum())
    return {
        "n0": n0,
        "n1": n1,
        "flips_0_to_1": up,
        "flips_1_to_0": down,
        "rate_0_to_1": up / n0 if n0 else None,
        "rate_1_to_0": down / n1 if n1 else None,
        "mean_delta_p": float((after - before).mean()),
    }


def group_effects(y, before, after, names, same):
    """Condition on the input group separately from the predicted class."""
    for label in (1, 0):
        keep = y == label
        old, new = before[keep], after[keep]
        d = new - old
        yield {
            "label": label,
            "group": names[label],
            "n": int(keep.sum()),
            "already_present": int(same[keep].sum()),
            "p_a_before": float(old.mean()),
            "p_a_after": float(new.mean()),
            "mean_delta_p_a": float(d.mean()),
            "median_delta_p_a": float(np.median(d)),
            "mean_abs_delta_p_a": float(np.abs(d).mean()),
            "fraction_calls_changed": float(((old > 0.5) != (new > 0.5)).mean()),
            "accuracy_before": float(((old > 0.5) == label).mean()),
            "accuracy_after": float(((new > 0.5) == label).mean()),
        }


def perturb(model, test, panel, folder, before, position, names):
    original = probabilities(before, len(test.y))
    y = np.asarray(test.y)
    baseline = metrics(y, original)
    summary, effects, comparisons = [], [], []
    legacy_calls = {}

    def paired_rows():
        for name, motif in panel.items():
            edited = [substitute(s, motif, position) for s in test.seqs]
            after = probabilities(model.score(edited), len(test.y))
            legacy_calls[motif] = (after > 0.5).astype(np.uint8)
            same = np.array([s == e for s, e in zip(test.seqs, edited, strict=True)])
            start = (len(test.seqs[0]) - len(motif)) // 2 if position is None else position
            info = {"motif": name, "motif_sequence": motif, "offset": start}
            summary.append(
                dict(**info, already_present=int(same.sum()), **flip_counts(original, after))
            )
            effects.extend(
                dict(**info, **rec) for rec in group_effects(y, original, after, names, same)
            )
            modified = metrics(y, after)
            comparison = dict(**info)
            for metric in ("auroc", "average_precision", "accuracy", "sensitivity", "specificity"):
                comparison[metric + "_before"] = baseline[metric]
                comparison[metric + "_after"] = modified[metric]
                comparison["delta_" + metric] = modified[metric] - baseline[metric]
            comparisons.append(comparison)
            for i, uid in enumerate(test.ids):
                yield (
                    uid,
                    test.y[i],
                    names[test.y[i]],
                    name,
                    start,
                    int(same[i]),
                    original[i],
                    after[i],
                    after[i] - original[i],
                    int(original[i] > 0.5),
                    int(after[i] > 0.5),
                )

    table(
        folder / "paired.tsv.gz",
        (
            "id",
            "label",
            "group",
            "motif",
            "offset",
            "already_present",
            "p_a_before",
            "p_a_after",
            "delta_p_a",
            "call_before",
            "call_after",
        ),
        paired_rows(),
    )
    for file, rows in (("flips", summary), ("by_group", effects), ("discrimination", comparisons)):
        table(folder / (file + ".tsv"), rows[0].keys(), (row.values() for row in rows))
    # Legacy wide table has one prediction column per distinct DNA string.
    table(
        folder / "motif_results.csv",
        (
            "OriginalSequence",
            "TrueLabel",
            "PredictedLabel_Original",
            *(f"PredictedLabel_Modified_{m}" for m in legacy_calls),
        ),
        zip(test.seqs, y, (original > 0.5).astype(np.uint8), *legacy_calls.values(), strict=True),
    )
    # Preserve the lab's original motif/flip table schema, with NA for a zero denominator.
    table(
        folder / "motif_results_flip_stats.csv",
        (
            "Motif",
            "Total_1s",
            "Total_0s",
            "Flips_1_to_0",
            "Flips_0_to_1",
            "FlipRate_1_to_0",
            "FlipRate_0_to_1",
        ),
        (
            (
                r["motif_sequence"],
                r["n1"],
                r["n0"],
                r["flips_1_to_0"],
                r["flips_0_to_1"],
                r["rate_1_to_0"],
                r["rate_0_to_1"],
            )
            for r in summary
        ),
    )
