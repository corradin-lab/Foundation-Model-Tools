"""Prepare balanced, disjoint splits from user-supplied BED or FASTA groups."""

import gzip
import hashlib
import random
import re
import shutil
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass

from . import __version__
from .files import commit, sha, stage, table

COMPLEMENT = str.maketrans("ACGT", "TGCA")


def canonical(sequence):
    return min(sequence, sequence.translate(COMPLEMENT)[::-1])


def seq_id(sequence):
    return hashlib.sha256(canonical(sequence).encode("ascii")).hexdigest()


def purpose_seed(base, study, purpose, rep=0):
    key = f"two-groups-v1|{base}|{study}|{purpose}|{rep}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def plan(base, study, rep, prefix=""):
    result = {
        k: purpose_seed(base, study, prefix + k, rep)
        for k in ("draw_a", "draw_b", "order", "loader")
    }
    if rep:
        result["model"] = base + rep - 1
    return result


class Reference:
    """Build a FASTA offset index in the same pass as the source checksum.

    Each contig must have fixed wrapping except for its last line. No writes
    beside the reference and no risk of using a stale .fai on a shared drive.
    """

    def __init__(self, fp):
        self.fp = fp
        digest = hashlib.sha256()
        self.index = {}
        name = None
        offset = 0
        previous = None
        for line in fp:
            digest.update(line)
            offset += len(line)
            if line.startswith(b">"):
                fields = line[1:].split()
                if not fields:
                    raise ValueError("Missing FASTA contig name")
                name = fields[0].decode("ascii")
                if name in self.index:
                    raise ValueError(f"Duplicate FASTA contig {name}")
                info = self.index[name] = [0, offset, 0, 0]
                previous = None
                continue
            if name is None:
                raise ValueError("Expected plain, uncompressed FASTA beginning with >")
            bases = line.rstrip(b"\r\n")
            if not bases.isalpha():
                raise ValueError(f"Invalid FASTA line on {name}")
            if previous is None:
                info[2:] = [len(bases), len(line)]
            elif previous != tuple(info[2:]) or len(bases) > info[2]:
                raise ValueError(f"Inconsistent FASTA wrapping on {name}")
            info[0] += len(bases)
            previous = (len(bases), len(line))
        if not self.index or any(x[0] == 0 for x in self.index.values()):
            raise ValueError("Reference is empty or has an empty contig")
        self.checksum = digest.hexdigest()
        self.alias = defaultdict(list)
        for c in self.index:
            self.alias[self.key(c)].append(c)

    @staticmethod
    def key(c):
        return c.removeprefix("chr")

    def resolve(self, name):
        if name in self.index:
            return name
        names = self.alias.get(self.key(name), [])
        return names[0] if len(names) == 1 else None

    def fetch(self, chrom, start, end):
        size, offset, bases, width = self.index[chrom]
        if not 0 <= start < end <= size:
            raise ValueError("Sequence outside reference")

        def addr(i):
            return offset + (i // bases) * width + i % bases

        self.fp.seek(addr(start))
        raw = self.fp.read(addr(end - 1) + 1 - addr(start)).translate(None, b"\r\n")
        if len(raw) != end - start:
            raise ValueError("FASTA offset mismatch")
        return raw.decode("ascii").upper()


@dataclass(frozen=True, slots=True)
class Window:
    chrom: str
    start: int
    end: int
    raw_start: int
    raw_end: int
    line: int
    label: int
    sequence: str
    uid: str

    def span(self):
        return self.chrom, min(self.start, self.raw_start), max(self.end, self.raw_end)


class Intervals:
    """Sorted unions of half-open intervals indexed by chromosome."""

    def __init__(self, spans):
        groups = defaultdict(list)
        for chrom, a, b in spans:
            groups[chrom].append((a, b))
        self.index = {}
        for chrom, intervals in groups.items():
            starts, ends = [], []
            for a, b in sorted(intervals):
                if ends and a <= ends[-1]:
                    ends[-1] = max(ends[-1], b)
                else:
                    starts.append(a)
                    ends.append(b)
            self.index[chrom] = starts, ends

    def intersects(self, chrom, a, b):
        starts, ends = self.index.get(chrom, ((), ()))
        i = bisect_right(ends, a)
        return i < len(starts) and starts[i] < b


def read_bed(path, ref, build, label, width, spans, rejects):
    stats = Counter()

    def skip(line, why):
        stats[why] += 1
        rejects.append((label, line, why))

    opener = gzip.open if path.suffix == ".gz" else open
    result = []
    seen = set()
    with opener(path, "rt", encoding="utf-8-sig") as fp:
        for n, line in enumerate(fp, 1):
            line = line.strip()
            if not line or line.startswith(("#", "track ", "browser ")):
                header = re.match(
                    r"^#\s*(?:genome-build|assembly)\s*[=:]\s*(\S+)", line, re.IGNORECASE
                )
                if header and header[1].lower() != build.lower():
                    raise ValueError(f"{path} declares {header[1]}, expected {build}")
                continue
            stats["rows"] += 1
            fields = line.split()
            try:
                c = ref.resolve(fields[0])
                a, b = int(fields[1]), int(fields[2])
            except (ValueError, IndexError):
                skip(n, "malformed")
                continue
            if not c:
                skip(n, "unknown_contig")
                continue
            size = ref.index[c][0]
            if not 0 <= a < b <= size:
                skip(n, "invalid_interval")
                continue
            lo = (a + b) // 2 - width // 2
            hi = lo + width
            # Reserve both the recorded interval and the centered DNA window.
            spans.append((c, min(a, max(0, lo)), max(b, min(hi, size))))
            if lo < 0 or hi > size:
                skip(n, "boundary")
                continue
            if (c, lo) in seen:
                skip(n, "duplicate_window")
                continue
            seen.add((c, lo))
            seq = ref.fetch(c, lo, hi)
            if re.fullmatch("[ACGT]+", seq) is None:
                skip(n, "ambiguous_sequence")
                continue
            result.append(Window(c, lo, hi, a, b, n, label, seq, seq_id(seq)))
    return result, stats


def fasta_records(path):
    """Yield record header line, identifier and sequence without loading whole files."""
    opener = gzip.open if path.suffix == ".gz" else open
    header = None
    line = 0
    seq = []
    with opener(path, "rt", encoding="utf-8-sig") as fp:
        for i, text in enumerate(fp, 1):
            text = text.strip()
            if not text:
                continue
            if text.startswith(">"):
                if header is not None:
                    yield line, header, "".join(seq).upper()
                line, header, seq = i, text[1:].strip(), []
            elif header is None:
                raise ValueError(f"{path} is missing a FASTA header on line {i}")
            else:
                seq.append(text)
    if header is not None:
        yield line, header, "".join(seq).upper()


def read_fasta(path, label, width, rejects):
    stats, rows = Counter(), []
    for line, header, seq in fasta_records(path):
        stats["rows"] += 1
        start = (len(seq) - width) // 2
        trim = seq[start : start + width]
        if not header:
            why = "missing_header"
        elif len(seq) < width:
            why = "short_sequence"
        elif not re.fullmatch("[ACGT]+", trim):
            why = "ambiguous_sequence"
        else:
            if len(seq) > width:
                stats["center_cropped"] += 1
            # Use a unique record namespace, never infer chromosomes from FASTA IDs.
            name = f"{label}/{line}/{header.split()[0]}"
            rows.append(
                Window(name, start, start + width, 0, len(seq), line, label, trim, seq_id(trim))
            )
            continue
        stats[why] += 1
        rejects.append((label, line, why))
    return rows, stats


def candidates(args, ref):
    rejects, groups, counts, spans = [], {}, {}, {0: [], 1: []}
    for y, path in ((1, args.group_a), (0, args.group_b)):
        if args.format == "bed":
            groups[y], counts[y] = read_bed(
                path, ref, args.genome_build, y, args.width, spans[y], rejects
            )
        else:
            groups[y], counts[y] = read_fasta(path, y, args.width, rejects)
    conflicts = {r.uid for r in groups[1]}.intersection(r.uid for r in groups[0])
    for y in (1, 0):
        protected = Intervals(spans[1 - y])
        seen = set()
        clean = []
        for r in groups[y]:
            if r.uid in conflicts:
                reason = "conflicting_label"
            elif protected.intersects(*r.span()):
                reason = "cross_group_overlap"
            elif r.uid in seen:
                reason = "duplicate_or_rc"
            else:
                seen.add(r.uid)
                clean.append(r)
                continue
            counts[y][reason] += 1
            rejects.append((y, r.line, reason))
        counts[y]["usable"] = len(clean)
        groups[y] = clean
    return groups, {str(k): dict(v) for k, v in counts.items()}, rejects


def draw(groups, count, seeds, guard, name):
    """Partial Fisher-Yates shuffle, without replacement within each replicate."""
    bins = defaultdict(list)
    chosen = []
    for y, purpose in ((1, "draw_a"), (0, "draw_b")):
        pool = groups[y]
        rng = random.Random(seeds[purpose])
        swaps = {}
        used = 0
        for i in range(len(pool)):
            j = rng.randrange(i, len(pool))
            r = pool[swaps.get(j, j)]
            swaps[j] = swaps.get(i, i)
            swaps.pop(i, None)
            if guard.intersects(*r.span()):
                continue
            width = r.end - r.start
            keys = [(r.chrom, k) for k in range(r.start // width, (r.end - 1) // width + 1)]
            # Identical within-split policy for the two user-defined groups.
            if any(
                min(r.end, old.end) > max(r.start, old.start)
                for key in keys
                for old in bins.get(key, ())
            ):
                continue
            for key in keys:
                bins[key].append(r)
            chosen.append(r)
            used += 1
            if used == count:
                break
        if used < count:
            raise ValueError(
                f"{name} needs {count} examples of label {y}, selected {used} "
                "after filtering. Check the group inputs and assembly or reduce split sizes."
            )
    random.Random(seeds["order"]).shuffle(chosen)
    return chosen


def export(folder, name, rows, fmt, names):
    folder.mkdir(exist_ok=True, parents=True)
    table(folder / (name + ".csv"), ("sequence", "label"), ((r.sequence, r.label) for r in rows))
    table(
        folder / (name + ".regions.tsv.gz"),
        (
            "id",
            "chrom" if fmt == "bed" else "record",
            "start",
            "end",
            "source_start",
            "source_end",
            "source_line",
            "label",
            "group",
        ),
        (
            (
                r.uid,
                r.chrom,
                r.start,
                r.end,
                r.raw_start,
                r.raw_end,
                r.line,
                r.label,
                names[r.label],
            )
            for r in rows
        ),
    )


def prepare(args):
    config = {
        k: getattr(args, k)
        for k in (
            "genome_build",
            "width",
            "seed",
            "study",
            "format",
            "name_a",
            "name_b",
            "per_class",
            "dev_per_class",
            "test_per_class",
            "replicates",
        )
    }
    if args.seed < 0 or args.seed + args.replicates > 2**32:
        raise ValueError("Choose a nonnegative seed that leaves 32-bit space for all replicates")
    names = {1: args.name_a.strip(), 0: args.name_b.strip()}
    if any(not v or not v.isprintable() or len(v) > 60 or v[0] in "=+-@" for v in names.values()):
        raise ValueError(
            "Use printable group names of 1 to 60 characters with no spreadsheet formulas"
        )
    if names[1].casefold() == names[0].casefold():
        raise ValueError("Choose distinct group names")
    config.update(name_a=names[1], name_b=names[0])
    if args.group_a.samefile(args.group_b):
        raise ValueError("Supply two different group files")
    if not args.study.strip() or (args.format == "bed" and not (args.genome_build or "").strip()):
        raise ValueError("Missing build or study identifier")
    sources = {"group_a": args.group_a, "group_b": args.group_b}
    if args.format == "bed":
        sources["reference"] = args.reference
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Choose a fresh --out directory for preparation. Use train to resume.")
    before = {k: (p.stat().st_size, p.stat().st_mtime_ns) for k, p in sources.items()}
    with stage(args.out / "data") as dst:
        if args.format == "bed":
            print(f"Reading reference and two BED files for {args.genome_build}", flush=True)
            with args.reference.open("rb") as stream:
                ref = Reference(stream)
                if args.reference_sha256 and ref.checksum != args.reference_sha256.lower():
                    raise ValueError("Reference does not match --reference-sha256")
                groups, counts, rejects = candidates(args, ref)
        else:
            print(
                "FASTA records have no genomic overlap check. Checking sequence identity only.",
                flush=True,
            )
            groups, counts, rejects = candidates(args, None)
        hashes = {
            k: {"name": p.name, "sha256": ref.checksum if k == "reference" else sha(p)}
            for k, p in sources.items()
        }
        if before != {k: (p.stat().st_size, p.stat().st_mtime_ns) for k, p in sources.items()}:
            raise ValueError("An input changed while preparing the data")
        print("Group QC", counts, flush=True)
        table(
            dst / "groups.tsv",
            ("label", "group", "input", "usable"),
            (
                (y, names[y], hashes[key]["name"], counts[str(y)]["usable"])
                for y, key in ((1, "group_a"), (0, "group_b"))
            ),
        )
        table(dst / "exclusions.tsv.gz", ("label", "source_line", "reason"), rejects)
        plans = {}
        fixed = []
        for name, size in (("test", args.test_per_class), ("dev", args.dev_per_class)):
            seeds = plan(args.seed, args.study, 0, name + "_")
            rows = draw(groups, size, seeds, Intervals(r.span() for r in fixed), name)
            export(dst, name, rows, args.format, names)
            plans[name] = seeds
            fixed.extend(rows)
        guard = Intervals(r.span() for r in fixed)
        for i in range(1, args.replicates + 1):
            name = f"rep_{i:03d}"
            seeds = plan(args.seed, args.study, i)
            rows = draw(groups, args.per_class, seeds, guard, name)
            export(dst / name, "train", rows, args.format, names)
            # Each replicate is also a portable DNABERT-2 CSV directory.
            for filename in ("dev.csv", "test.csv"):
                shutil.copyfile(dst / filename, dst / name / filename)
            plans[name] = seeds
            print(f"Prepared {name} with {len(rows):,} training examples", flush=True)
        commit(
            dst,
            {
                "version": __version__,
                "config": config,
                "inputs": hashes,
                "qc": counts,
                "seeds": plans,
            },
        )
    (args.out / ".gitignore").write_text("# Generated study data and weights stay local.\n*\n")
