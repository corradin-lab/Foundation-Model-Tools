"""Collect matched holdout metrics and paired, directional flip rates."""

import statistics
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from . import __version__
from .evaluation import BASE, FINE, KMER, metrics
from .files import commit, records, sha, table, verify
from .motifs import panel_key, probabilities
from .workflow import check_fit, group_names, split

COLORS = {FINE: "#5281A6", BASE: "#6A6A6A", KMER: "#2F8347"}
NAMES = {FINE: "Fine-tuned DNABERT-2", BASE: "Frozen DNABERT-2 + LR", KMER: "4-mer logistic"}
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "dnabert2_motif",
        "text.parse_math": False,
    }
)


def stats(values):
    numbers = [float(x) for x in values if x not in (None, "NA")]
    return (
        len(numbers),
        statistics.mean(numbers) if numbers else None,
        statistics.stdev(numbers) if len(numbers) > 1 else None,
    )


def save(fig, stem):
    for fmt in ("svg", "png", "pdf"):
        meta = {"Date": None} if fmt == "svg" else {"CreationDate": None} if fmt == "pdf" else {}
        fig.savefig(stem.with_suffix("." + fmt), dpi=300, bbox_inches="tight", metadata=meta)
    plt.close(fig)


def roc_steps(y, p):
    # Keep the two endpoints at each false-positive count. Interpolate only
    # inside tied-score blocks. This preserves each empirical ROC area.
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    n = int(np.sum(y == 0))
    g = np.arange(n + 1)
    x = np.rint(fpr * n).astype(int)
    left = np.searchsorted(x, g, side="left")
    right = np.searchsorted(x, g, side="right") - 1
    lo, hi = tpr[left].copy(), tpr[right].copy()
    gap = x[left] != g
    a, b = right[gap], left[gap]
    lo[gap] = hi[gap] = tpr[a] + (tpr[b] - tpr[a]) * (g[gap] - x[a]) / (x[b] - x[a])
    return np.repeat(g / n, 2), np.stack((lo, hi), axis=1).reshape(-1)


def curves(y, p):
    f, t = roc_steps(y, p)
    prec, recall, _ = precision_recall_curve(y, p)
    n = int(y.sum())
    k = np.rint(recall[::-1] * n).astype(int)
    pr = prec[::-1][np.searchsorted(k, np.arange(n + 1), side="left")]
    return (f, t), (np.arange(n + 1) / n, pr)


def benchmark(dst, data, test, names, seed, permutations=999):
    """Rank-sum randomization on one score per test locus after averaging across fits."""
    from scipy.stats import rankdata

    y = np.asarray(test.y)
    values = {name: np.mean([r[2] for r in runs], axis=0) for name, runs in data.items()}
    table(
        dst / "holdout_mean_scores.tsv.gz",
        ("id", "label", "group", *values),
        zip(test.ids, y, (names[t] for t in y), *values.values(), strict=True),
    )
    n1, n0 = int(y.sum()), int((1 - y).sum())
    ranks = np.array([rankdata(p, method="average") for p in values.values()])
    observed = ranks[:, y == 1].sum(axis=1)
    hits = np.zeros(len(values), dtype=int)
    rng = np.random.default_rng(seed)
    for _ in range(permutations):
        shuffled = rng.permutation(y)
        hits += ranks[:, shuffled == 1].sum(axis=1) >= observed
    rows = []
    for i, (model, scores) in enumerate(values.items()):
        auc_rank = (observed[i] - n1 * (n1 + 1) / 2) / (n1 * n0)
        result = metrics(y, scores)
        if abs(auc_rank - result["auroc"]) > 1e-10:
            raise ValueError("Score ranks disagree with AUROC")
        rows.append(
            dict(
                model=model,
                n_runs=len(data[model]),
                group_a=names[1],
                group_b=names[0],
                **result,
                label_permutations=permutations,
                permutation_seed=seed,
                p_auroc_greater=(int(hits[i]) + 1) / (permutations + 1),
            )
        )
    table(dst / "ensemble_benchmark.tsv", rows[0], (r.values() for r in rows))


def paired_summary(dst, stem, rows, keys):
    """Summarize paired changes across draws without treating rows as independent draws."""
    table(dst / (stem + "_by_run.tsv"), rows[0], (r.values() for r in rows))
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in keys)].append(r)
    fields = [k for k in rows[0] if k not in (*keys, "replicate", "seed")]
    results = []
    for key, group in grouped.items():
        rec = dict(zip(keys, key, strict=True))
        rec["n_runs"] = len(group)
        for field in fields:
            _, mean, sd = stats(row[field] for row in group)
            rec[field] = mean
            rec[field + "_sd"] = sd
        results.append(rec)
    table(dst / (stem + ".tsv"), results[0], (r.values() for r in results))
    return results


def effect_figure(dst, effects, names, panel):
    """Signed mean change by true group, with across-fit SD when defined."""
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.52 * len(panel) + 1.6)))
    y = np.arange(len(panel))
    ax.axvline(0, color="#536676", lw=0.9, ls="--")
    for label, delta, color in ((1, -0.14, "#3775A2"), (0, 0.14, "#C8668D")):
        rows = [r for r in effects if int(r["label"]) == label]
        means = np.array([r["mean_delta_p_a"] for r in rows])
        sd = [r["mean_delta_p_a_sd"] or 0 for r in rows]
        ax.hlines(y + delta, 0, means, color=color, lw=2, alpha=0.5)
        ax.errorbar(
            means,
            y + delta,
            xerr=sd,
            fmt="o",
            color=color,
            markersize=6,
            elinewidth=1.2,
            capsize=2.5,
            label=names[label],
        )
    ax.set_yticks(y, list(panel))
    ax.set(
        ylim=(len(panel) - 0.45, -0.55),
        xlabel=f"Change in P({names[1]}) after substitution",
        title="Mean prediction shift by original group",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    save(fig, dst / "motif_effects")


def classification(dst, data, test, names, seed):
    y = np.asarray(test.y)
    coordinates = []
    rows = []
    summary = []
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.65))
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall curve")
    axes[0].plot([0, 1], [0, 1], "--", color="#AAB3BC", lw=0.85)
    axes[1].axhline(y.mean(), ls="--", color="#AAB3BC", lw=0.85)
    for name, runs in data.items():
        run_metrics = []
        points = []
        for i, model_seed, p in runs:
            result = metrics(y, p)
            run_metrics.append(result)
            rows.append(dict(replicate=i, seed=model_seed, model=name, **result))
            roc, pr = curves(y, p)
            if (
                abs(auc(*roc) - result["auroc"]) > 1e-9
                or abs(pr[1][1:].mean() - result["average_precision"]) > 1e-9
            ):
                raise ValueError("Curve and tabulated area differ")
            points.append((roc, pr))
        for key in run_metrics[0]:
            n, mean, sd = stats(row[key] for row in run_metrics)
            summary.append((name, key, n, mean, sd))
        for j, metric in enumerate(["auroc", "average_precision"]):
            x = points[0][j][0]
            values = np.array([row[j][1] for row in points])
            center = values.mean(axis=0)
            dev = values.std(axis=0, ddof=1) if len(runs) > 1 else None
            color = COLORS[name]
            if dev is not None:
                axes[j].fill_between(
                    x,
                    np.maximum(0, center - dev),
                    np.minimum(1, center + dev),
                    color=color,
                    alpha=0.135,
                    lw=0,
                    step="pre" if j else None,
                )
            n, mean, sd = stats(row[metric] for row in run_metrics)
            label = f"{NAMES[name]}   {mean:.3f}" + (f" ± {sd:.3f}" if sd is not None else "")
            axes[j].plot(
                x,
                center,
                color=color,
                lw=2.2,
                label=label,
                solid_capstyle="round",
                drawstyle="steps-pre" if j else "default",
            )
            coordinates.extend(
                (name, metric, xi, yi, dev[a] if dev is not None else None)
                for a, (xi, yi) in enumerate(zip(x, center))
            )
    for ax in axes:
        ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.03))
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.21), fontsize=8.5)
    fig.suptitle(f"{names[1]} (1)  vs  {names[0]} (0)", y=1.06, fontsize=12, weight="bold")
    fig.subplots_adjust(wspace=0.35, bottom=0.26)
    save(fig, dst / "heldout_curves")
    benchmark(dst, data, test, names, seed)
    table(dst / "curve_points.tsv", ("model", "metric", "x", "mean_y", "sd_y"), coordinates)
    table(dst / "metrics_by_run.tsv", rows[0].keys(), (r.values() for r in rows))
    table(dst / "metrics_summary.tsv", ("model", "metric", "n_valid", "mean", "sd"), summary)


def motif_plot(dst, rows, panel, names):
    table(dst / "motif_flip_by_run.tsv", rows[0].keys(), (row.values() for row in rows))
    groups = defaultdict(list)
    for row in rows:
        groups[row["motif"]].append(row)
    results = []
    for name, seq in panel.items():
        group = groups[name]
        info = {
            "motif": name,
            "motif_sequence": seq,
            "offset": group[0]["offset"],
            "n_runs": len(group),
        }
        for field in ("rate_0_to_1", "rate_1_to_0", "mean_delta_p"):
            n, mean, sd = stats(row[field] for row in group)
            info.update({field + "_n": n, field: mean, field + "_sd": sd})
        results.append(info)
    table(dst / "motif_flip_summary.tsv", results[0].keys(), (r.values() for r in results))
    results.sort(key=lambda r: -(r["rate_0_to_1"] if r["rate_0_to_1"] is not None else -1))
    fig, ax = plt.subplots(figsize=(6, max(2.6, 0.4 * len(results) + 1.4)))
    limit = 0.01
    for field, sign, color, legend in (
        ("rate_1_to_0", -1, "#D77D9C", f"{names[1]} → {names[0]}"),
        ("rate_0_to_1", 1, "#4C86B2", f"{names[0]} → {names[1]}"),
    ):
        for j, rec in enumerate(results):
            v = rec[field]
            sd = rec[field + "_sd"]
            ax.barh(
                j,
                sign * (v or 0),
                height=0.6,
                color=color,
                edgecolor="#18252C",
                linewidth=0.55,
                label=legend if j == 0 else None,
            )
            if v is None or v == 0:
                ax.annotate(
                    "NA" if v is None else "0%",
                    (0, j),
                    xytext=(sign * 14, 0),
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    fontsize=8,
                )
            else:
                limit = max(limit, v + (sd or 0))
                if sd is not None:
                    ax.errorbar(sign * v, j, xerr=sd, fmt="none", color="#18252C", lw=1.4)
    ax.axvline(0, color="#18252C", lw=1, ls=":")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(lambda x, _: f"{abs(x):.1%}")
    ax.set_yticks(range(len(results)), [r["motif"] for r in results])
    ax.set(
        xlim=(-1.1 * limit, 1.1 * limit),
        ylim=(len(results) - 0.45, -0.55),
        xlabel="Directional flip rate",
        title="Prediction changes after motif substitution",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=1 if max(map(len, names.values())) > 17 else 2,
        frameon=False,
    )
    save(fig, dst / "motif_flips")


def summarize(root, meta, panel, position):
    from .overview import write_overview

    key = panel_key(panel, position)
    test = split(root / "data", "test", meta)
    source = sha(root / "data" / "manifest.json")
    config = meta["config"]
    data = defaultdict(list)
    flips, sources, effects, changes = [], [], [], []
    names = group_names(meta)
    settings = None
    for i in range(1, config["replicates"] + 1):
        tag = f"rep_{i:03d}"
        base = root / "results" / tag
        fit = base / "fit"
        info = check_fit(fit, source, tag)
        settings = settings or info["settings"]
        if info["settings"] != settings or info["seeds"] != meta["seeds"][tag]:
            raise ValueError(f"Cannot combine different training configurations at {tag}")
        scores = list(records(fit / "predictions.tsv.gz"))
        if [r["id"] for r in scores] != test.ids or [int(r["label"]) for r in scores] != test.y:
            raise ValueError(f"Changed test order or labels in {tag}")
        seed = info["seeds"]["model"]
        for name in [KMER, BASE, FINE] if settings["baselines"] else [FINE]:
            p = probabilities([float(r[name]) for r in scores], len(test.y))
            data[name].append((i, seed, p))
        identity = {"replicate": i, "fit": sha(fit / "manifest.json")}
        if panel:
            folder = base / key
            panel_info = verify(folder)
            lines = list(records(folder / "flips.tsv"))
            if (
                panel_info["fit_sha256"] != identity["fit"]
                or panel_info["motifs"] != panel
                or panel_info["position"] != position
                or [r["motif"] for r in lines] != list(panel)
                or any(int(r["n0"]) + int(r["n1"]) != len(test.y) for r in lines)
            ):
                raise ValueError(f"Unexpected motif panel or denominator at {tag}")
            by_group = list(records(folder / "by_group.tsv"))
            edited = list(records(folder / "discrimination.tsv"))
            if (
                [(r["motif"], int(r["label"]), r["group"]) for r in by_group]
                != [(name, label, names[label]) for name in panel for label in (1, 0)]
                or [r["motif"] for r in edited] != list(panel)
                or any(int(r["n"]) != len(test.y) // 2 for r in by_group)
            ):
                raise ValueError(f"Incomplete group or discrimination records at {tag}")
            effects.extend(dict(replicate=i, seed=seed, **r) for r in by_group)
            changes.extend(dict(replicate=i, seed=seed, **r) for r in edited)
            identity["motif"] = sha(folder / "manifest.json")
            flips.extend(dict(replicate=i, seed=seed, **r) for r in lines)
        sources.append(identity)
    dst = root / "summary" / key
    dst.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dst) as tmp:
        tmp = Path(tmp)
        classification(tmp, data, test, names, config["seed"])
        if panel:
            motif_plot(tmp, flips, panel, names)
            paired_summary(
                tmp, "motif_discrimination", changes, ("motif", "motif_sequence", "offset")
            )
            summary = paired_summary(
                tmp,
                "motif_by_group",
                effects,
                ("motif", "motif_sequence", "offset", "label", "group", "n"),
            )
            effect_figure(tmp, summary, names, panel)
        write_overview(tmp, config, settings, panel, NAMES)
        commit(
            tmp,
            {
                "report_version": __version__,
                "data_sha256": source,
                "settings": settings,
                "config": config,
                "sources": sources,
                "panel": panel,
                "position": position,
            },
        )
        for path in sorted(tmp.iterdir(), key=lambda f: f.name.startswith("manifest.")):
            path.replace(dst / path.name)
    print("Open the report at", dst / "report.html", flush=True)
    print(f"Held-out results for {names[1]} (1) vs {names[0]} (0), {len(sources)} fit(s)")
    for r in records(dst / "metrics_summary.tsv"):
        if r["metric"] == "auroc":
            print(f"  {r['model']} mean AUROC {float(r['mean']):.4f}")
    if panel:
        print(
            "See motif_by_group.tsv for score shifts and motif_discrimination.tsv for changes in separation."
        )
