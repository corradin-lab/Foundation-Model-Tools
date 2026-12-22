"""Build a self-contained results page from the verified summary tables and figures."""

from base64 import b64encode
from html import escape

from .files import records

STYLE = """
* {box-sizing:border-box}
body {margin:auto; max-width:1040px; padding:34px 5%; font:16px/1.55 system-ui,sans-serif;
color:#203344; background:#fff}
header {border-top:5px solid #3775a2; padding:20px 0 10px}
small {color:#315e7c; font-weight:700; letter-spacing:.11em}
h1,h2 {line-height:1.2; margin:12px 0; color:#152e40}
h1 {font-size:clamp(26px,4vw,38px)}
h2 {font-size:23px; margin-top:35px; border-top:1px solid #ccdce5; padding-top:20px}
p {margin:10px 0 16px; max-width:86ch}
div {overflow:auto}
table {border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums;
font-size:14px; margin:8px 0; text-align:right}
th,td {text-align:right; padding:10px; border-bottom:1px solid #dae4eb}
td:first-child,th:first-child {text-align:left; overflow-wrap:anywhere; min-width:110px}
th {background:#edf4f8; color:#294861}
img {display:block; width:100%; max-width:780px; height:auto; margin:26px auto}
aside {border-left:4px solid #c8668d; background:#fbf1f5; padding:12px 16px; margin-top:25px}
@media print {body {padding:0; font-size:11pt} table,img {break-inside:avoid} h2 {break-after:avoid}}
"""


def matrix(header, rows):
    def row(cells, tag):
        return "<tr>" + "".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in cells) + "</tr>"

    return (
        "<div><table><thead>"
        + row(header, "th")
        + "</thead><tbody>"
        + "".join(row(r, "td") for r in rows)
        + "</tbody></table></div>"
    )


def fmt(x, spec=".3f"):
    return "NA" if x == "NA" else format(float(x), spec)


def write_overview(folder, config, settings, panel, models):
    def figure(name, alt):
        payload = b64encode((folder / (name + ".png")).read_bytes()).decode("ascii")
        return f'<img alt="{alt}" src="data:image/png;base64,{payload}">'

    title = "DNABERT-2 fine-tuning" + (" and motif injection" if panel else "")
    a, b = escape(config["name_a"]), escape(config["name_b"])
    runs = config["replicates"]
    limit = settings["epochs"]
    parts = [
        (
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
        ),
        f"<title>{title}</title><style>{STYLE}</style><body>",
        f"<header><small>FOUNDATION MODEL TOOLS</small><h1>{title}</h1>",
        f"<p><strong>A</strong> &nbsp;{a} &nbsp; · &nbsp; <strong>B</strong> &nbsp;{b}</p>",
        (
            f"{config['width']} bp &nbsp; · &nbsp; {runs} training draw{'s' if runs != 1 else ''}"
            f" &nbsp; · &nbsp; Epoch limit {limit} &nbsp; · &nbsp; Seed {config['seed']}</header>"
        ),
        "<h2>01 &nbsp; Held-out classification</h2>",
        (
            f"<p>Each group contributed {config['per_class']:,} training, {config['dev_per_class']:,} validation "
            f"and {config['test_per_class']:,} test sequences per draw. "
            "A score above 0.5 produces an A call. The chance AUROC is 0.5.</p>"
        ),
    ]
    results = {}
    for r in records(folder / "metrics_summary.tsv"):
        results.setdefault(r["model"], {})[r["metric"]] = r

    def metric(r):
        return fmt(r["mean"]) + (" ± " + fmt(r["sd"]) if r["sd"] != "NA" else "")

    keys = ["auroc", "average_precision", "accuracy", "sensitivity", "specificity"]
    parts.append(
        matrix(
            ["Model", "AUROC", "Avg. precision", "Accuracy", "Sensitivity", "Specificity"],
            [[models[m], *(metric(results[m][k]) for k in keys)] for m in models if m in results],
        )
    )
    if runs > 1:
        parts.append(
            "<p>Mean and sample SD across fits on one shared test set. "
            "The shaded regions show one SD across fits.</p>"
        )
    parts.append(figure("heldout_curves", "Held-out ROC and precision–recall curves"))
    if panel:
        effects = {(r["motif"], r["label"]): r for r in records(folder / "motif_by_group.tsv")}
        flips = {r["motif"]: r for r in records(folder / "motif_flip_summary.tsv")}
        rows = []
        for change in records(folder / "motif_discrimination.tsv"):
            m = change["motif"]
            rows.append(
                [
                    m,
                    change["offset"],
                    *(fmt(effects[m, y]["mean_delta_p_a"], "+.4f") for y in ("1", "0")),
                    *(fmt(flips[m][k], ".1%") for k in ("rate_1_to_0", "rate_0_to_1")),
                    fmt(change["auroc_after"]),
                    fmt(change["delta_auroc"], "+.4f"),
                ]
            )
        parts.extend(
            [
                "<h2>02 &nbsp; Paired motif injection</h2>",
                (
                    "<p>Each motif replaces bases in a fresh copy of each held-out sequence. "
                    "Positive score changes favor A. The first two changes are grouped by original label. "
                    "Flip rates use the original predicted class as their denominator. NA means no qualifying calls.</p>"
                ),
                matrix(
                    [
                        "Motif",
                        "Start (0-based)",
                        "ΔP(A) in A",
                        "ΔP(A) in B",
                        "A → B",
                        "B → A",
                        "Edited AUROC",
                        "ΔAUROC",
                    ],
                    rows,
                ),
                (
                    "<p>Changes equal edited minus original scores. AUROC uses the original group labels. "
                    "With repeated fits, entries are means over the runs where each quantity is defined.</p>"
                ),
                figure("motif_effects", "Score shifts by input group"),
                figure("motif_flips", "Directional changes in predicted class"),
                (
                    "<aside>These are responses of the fine-tuned classifier to sequence substitutions. "
                    "A score shift in both groups can leave their separation unchanged. "
                    "Biological activity requires independent evidence.</aside>"
                ),
            ]
        )
    parts.append("</body></html>")
    (folder / "report.html").write_text("\n".join(parts), encoding="utf-8")
