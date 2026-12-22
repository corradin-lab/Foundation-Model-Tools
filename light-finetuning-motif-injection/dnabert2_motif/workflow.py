"""Orchestrate one or many independent fits. Publish each stage atomically."""

import importlib.metadata
import os
import platform
import time
from types import SimpleNamespace

import numpy as np

from . import COMPATIBLE_RUNS, __version__
from .evaluation import FINE, baselines, metrics, repository_metrics
from .files import commit, exclusive, records, sha, stage, table, verify, write_json
from .model import CHECKPOINT, REVISION, Classifier, schedule
from .motifs import panel_key, perturb, probabilities, read_motifs, substitute
from .prepare import Intervals, seq_id


def settings(args):
    schedule(args.epochs, 1, args.schedule_epochs)
    return {
        "checkpoint": CHECKPOINT,
        "revision": REVISION,
        "epochs": args.epochs,
        "schedule_epochs": args.schedule_epochs or max(30, args.epochs),
        "patience": args.patience,
        "learning_rate": args.learning_rate,
        "precision": args.precision,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "baselines": args.baselines,
    }


def environment():
    versions = {"python": platform.python_version(), "dnabert2_motif": __version__}
    for key in (
        "torch",
        "transformers",
        "scikit-learn",
        "numpy",
        "scipy",
        "einops",
        "tokenizers",
        "safetensors",
        "matplotlib",
    ):
        try:
            versions[key] = importlib.metadata.version(key)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"versions": versions, "slurm_job": os.environ.get("SLURM_JOB_ID")}


def split(root, name, meta):
    cfg = meta["config"]
    paths = [name + ".csv", name + ".regions.tsv.gz"]
    for rel in paths:
        if sha(root / rel) != meta["files"][rel]:
            raise ValueError(f"Modified input file {rel}")
    seqs, y, ids, spans = [], [], [], []
    for row, reg in zip(records(root / paths[0]), records(root / paths[1]), strict=True):
        s = row["sequence"]
        if (
            len(s) != cfg["width"]
            or seq_id(s) != reg["id"]
            or row["label"] != reg["label"]
            or row["label"] not in ("0", "1")
        ):
            raise ValueError(f"Sequence or label mismatch in {name}")
        seqs.append(s)
        ids.append(reg["id"])
        y.append(int(reg["label"]))
        spans.append(
            (
                reg["chrom"] if cfg["format"] == "bed" else reg["record"],
                min(int(reg["start"]), int(reg["source_start"])),
                max(int(reg["end"]), int(reg["source_end"])),
            )
        )
    count = cfg["per_class" if name.endswith("train") else name + "_per_class"]
    if len(set(ids)) != len(ids) or len(ids) != 2 * count or sum(y) != count:
        raise ValueError(f"Unexpected duplicates or class counts in {name}")
    return SimpleNamespace(ids=ids, seqs=seqs, y=y, spans=spans)


def encode_splits(model, *groups):
    seen = set()
    previous = []
    for group in groups:
        blocked = Intervals(previous)
        if any(blocked.intersects(*span) for span in group.spans):
            raise ValueError("Overlap between genomic splits")
        previous.extend(group.spans)
        group.tokens = model.encode(group.seqs)
        for tokens in group.tokens:
            if tokens in seen:
                raise ValueError("Repeated tokenized input within or across splits")
            seen.add(tokens)


def write_fit(dst, model, root, meta, tag, test, cfg):
    train = split(root, tag + "/train", meta)
    dev = split(root, "dev", meta)
    encode_splits(model, test, dev, train)
    seeds = meta["seeds"][tag]
    scores = baselines(model, train, test, seeds["model"]) if cfg["baselines"] else {}
    print(f"Fine-tuning all layers for up to {cfg['epochs']} epoch(s)", flush=True)
    info = model.fit(train.tokens, train.y, dev.tokens, dev.y)
    start = time.perf_counter()
    scores[FINE] = probabilities(model.infer(test.tokens), len(test.ids))
    elapsed = time.perf_counter() - start
    write_json(dst / "eval_results.json", repository_metrics(test.y, scores[FINE], elapsed))
    values = []
    for name, p in scores.items():
        scores[name] = probabilities(p, len(test.ids))
        values.append({"model": name, **metrics(test.y, scores[name])})
    table(dst / "metrics.tsv", values[0].keys(), (row.values() for row in values))
    names = group_names(meta)
    table(
        dst / "predictions.tsv.gz",
        ("id", "label", "group", *scores),
        zip(test.ids, test.y, (names[k] for k in test.y), *scores.values(), strict=True),
    )
    model.save(dst / "model.safetensors")
    commit(
        dst,
        dict(
            version=__version__,
            run=tag,
            class_names=names,
            data_sha256=sha(root / "manifest.json"),
            seeds=seeds,
            settings=cfg,
            training=info,
            runtime=model.runtime,
            n_train=len(train.ids),
            n_dev=len(dev.ids),
            n_test=len(test.ids),
            **environment(),
        ),
    )
    return scores[FINE]


def check_fit(folder, source, tag, weights=False):
    files = ["predictions.tsv.gz", "metrics.tsv"]
    if weights:
        files.append("model.safetensors")
    info = verify(folder, files)
    if (
        info["data_sha256"] != source
        or info["run"] != tag
        or info["version"] not in COMPATIBLE_RUNS
        or info["settings"]["revision"] != REVISION
    ):
        raise ValueError(f"Fit origin differs in {folder}")
    return info


def group_names(meta):
    return {1: meta["config"]["name_a"], 0: meta["config"]["name_b"]}


def panel_for(args, width):
    supplied = bool(args.motifs or args.motif)
    if getattr(args, "skip_injection", False) and supplied:
        raise ValueError("Do not supply motifs with --skip-injection")
    if not supplied:
        if args.command == "inject" or args.motif_position is not None:
            raise ValueError("Provide --motifs FILE or --motif NAME=DNA")
        return {}
    motifs = read_motifs(args.motifs, width, args.motif)
    for seq in motifs.values():
        substitute("A" * width, seq, args.motif_position)
    return motifs


def one(args, meta, tag, panel, cfg):
    root = args.out / "data"
    base = args.out / "results" / tag
    fit = base / "fit"
    target = base / panel_key(panel, args.motif_position)
    source = sha(root / "manifest.json")
    seeds = meta["seeds"][tag]
    test = split(root, "test", meta)
    model = None
    if not fit.exists():
        if cfg is None:
            raise ValueError(f"No fit in {base}. Run train first.")
        model = Classifier(cfg, seeds, args.device)
        with stage(fit) as dst:
            before = write_fit(dst, model, root, meta, tag, test, cfg)
    else:
        info = check_fit(fit, source, tag, weights=True)
        if cfg is not None and cfg != info["settings"]:
            raise ValueError(f"Training settings changed for {tag}. Use a new --out.")
        cfg = info["settings"]
        print(f"Reusing verified {tag} checkpoint results", flush=True)
    if not panel:
        return
    fit_sha = sha(fit / "manifest.json")
    if target.exists():
        m = verify(target)
        if (
            m["fit_sha256"] != fit_sha
            or m["motifs"] != panel
            or m["position"] != args.motif_position
        ):
            raise ValueError(f"Changed checkpoint or panel at {target}")
        return
    shift = 0.0
    if model is None:
        model = Classifier(cfg, seeds, args.device)
        model.restore(fit / "model.safetensors")
        # Always compute both sides of each comparison on the same device.
        before = probabilities(model.score(test.seqs), len(test.y))
        old = list(records(fit / "predictions.tsv.gz"))
        if [r["id"] for r in old] != test.ids:
            raise ValueError("Holdout order changed")
        shift = float(np.abs(before - np.array([float(r[FINE]) for r in old])).max())
    with stage(target) as dst:
        print(f"Testing {len(panel)} motif(s) on {len(test.y)} held-out sequences", flush=True)
        perturb(model, test, panel, dst, before, args.motif_position, group_names(meta))
        commit(
            dst,
            dict(
                version=__version__,
                fit_sha256=fit_sha,
                runtime=model.runtime,
                max_abs_rescore_difference=shift,
                motifs=panel,
                position=args.motif_position,
                **environment(),
            ),
        )
    print(f"Paired motif results saved in {target}", flush=True)


def execute(args):
    meta = verify(args.out / "data", [])
    if meta["version"] not in COMPATIBLE_RUNS:
        raise ValueError("Use the same package version that created this data")
    cfg = settings(args) if args.command in ("train", "run") else None
    if cfg and cfg["baselines"] and meta["config"]["width"] < 4:
        raise ValueError("4-mer baseline requires --width >= 4")
    panel = panel_for(args, meta["config"]["width"])
    n = meta["config"]["replicates"]
    rep = getattr(args, "replicate", None)
    if rep is not None and not 1 <= rep <= n:
        raise ValueError(f"Expected --replicate between 1 and {n}")
    if args.command != "summarize":
        for i in [rep] if rep else range(1, n + 1):
            tag = f"rep_{i:03d}"
            print(f"{tag} of {n} · model seed {meta['seeds'][tag]['model']}", flush=True)
            with exclusive(args.out / "locks" / (tag + ".lock")):
                one(args, meta, tag, panel, cfg)
    if rep is None:
        from .report import summarize

        with exclusive(args.out / "locks" / "summary.lock"):
            summarize(args.out, meta, panel, args.motif_position)
