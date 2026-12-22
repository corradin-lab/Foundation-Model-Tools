# Light fine-tuning and motif injection with DNABERT-2

Run one command to fine-tune DNABERT-2 for **one epoch**, measure how well it separates two classes and test how each supplied motif changes its predictions. This [Foundation Model Tools](https://github.com/FatirQureshi/Foundation-Model-Tools) application uses your own regions and motif panel.

| Stage | What happens |
| --- | --- |
| 1. Prepare | Extract centered 200 bp windows from two BED files and a genome FASTA, or use two sequence FASTA files. Reserve balanced validation and test sets before drawing training examples. |
| 2. Fine-tune | Update the full DNABERT-2 model for one epoch by default. Save the selected checkpoint, seeds and scores on the unmodified test sequences. |
| 3. Inject motifs | Replace a stretch of bases in a fresh copy of each held-out sequence. Score that copy with the same checkpoint. Each motif is evaluated separately. |
| 4. Review | Open a single offline report with the original benchmark, group-specific score shifts, class flips and changes in discrimination. Per-sequence results are available separately. |

The training data never include the injected sequences produced by this workflow. The distribution contains no study datasets, default motif panel, genome or weights.

## Install

Use Python 3.10 or newer on Linux or macOS. Use a separate environment from the older scripts in the repository. Run the following from the repository root, or start inside the extracted package and skip the first line.

```bash
cd light-finetuning-motif-injection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[model]'
dnabert2-motif --help
```

For CUDA, install a compatible PyTorch build in this environment before installing the model extra. For preparation and reporting alone, use `python -m pip install .`. The CLI also runs as `python -m dnabert2_motif`.

The first model run fetches [zhihan1996/DNABERT-2-117M](https://huggingface.co/zhihan1996/DNABERT-2-117M/tree/7bce263b15377fc15361f52cfab88f8b586abda0). The loader uses `trust_remote_code=True` for this pinned revision. Review the linked code before running. Inputs and results stay local. On clusters, populate the Hugging Face cache on a permitted host and make it accessible to the compute nodes.

## Run the full workflow

Supply a tab-separated file with headers `MotifSequence` and `Motif` and one named DNA string per row. Replace the paths, group names and build below. Use a new, empty output directory outside your clone. Store the input files separately in a private directory. All examples below assume the package directory is current unless specified.

```bash
DATA=/path/to/my/inputs
RUN=/path/to/my/results/motif_study

dnabert2-motif run \
  --group-a "$DATA/set_a.bed" --name-a "Set A" \
  --group-b "$DATA/set_b.bed" --name-b "Set B" \
  --reference "$DATA/reference.fa" --genome-build hg38 \
  --per-class 10000 --dev-per-class 150 --test-per-class 1000 \
  --epochs 1 --replicates 1 --seed 3729 \
  --motifs "$DATA/motifs.tsv" --baselines \
  --out "$RUN"
```

Open `$RUN/summary/motifs_<id>/report.html` using the exact path printed at completion. The HTML file embeds all three figures and the summary tables, and contains no raw study sequences. It includes your group and motif names. For 25 training draws with one epoch each, change `--replicates 1` to `--replicates 25`. Raise `--epochs` only if you want each fit to run longer.

| Input | Numeric class | Prediction rule |
| --- | --- | --- |
| `--group-a` | 1 | P(A) above 0.5 |
| `--group-b` | 0 | P(A) at or below 0.5 |

The model sees sequence only. Scores measure evidence for group A under this balanced training design. They are not calibrated estimates of prevalence in a population. Choose A as the group of interest. `--name-a` and `--name-b` are display labels. Changing display names alone leaves the draw unchanged.

Each group needs at least 11,150 usable rows with the defaults, and may need more if regions overlap. For smaller datasets, lower **all three** counts. Example values are `--per-class 500 --dev-per-class 50 --test-per-class 100`. If a quota cannot be met, preparation stops and reports the shortage. It never duplicates observations to fill a quota.

### Already have sequences?

```bash
dnabert2-motif run --format fasta \
  --group-a "$DATA/set_a.fa.gz" --group-b "$DATA/set_b.fa.gz" \
  --name-a "Set A" --name-b "Set B" \
  --width 200 --per-class 500 --dev-per-class 50 --test-per-class 100 \
  --motifs "$DATA/motifs.tsv" --out "${RUN}_fasta"
```

FASTA mode center-crops longer records, leaving any odd extra base on the right. It skips short records, empty headers and ambiguous windows. No reference is required. Sequence identity checks include reverse complements. **FASTA headers do not establish genomic separation.** For coordinate-level checks, use BED mode.

## Test additional motifs without retraining

Use `inject` to evaluate another motif panel on the same held-out sequences. This step reloads the selected model from each fit. For classification alone, pass `--skip-injection` to `run` or omit the motif panel.

```bash
dnabert2-motif inject --out "$RUN" --motifs "$DATA/other_motifs.tsv"
```

Use exactly two tab-separated columns with headers `MotifSequence` and `Motif`, in either order. Supply one literal A/C/G/T sequence and a unique name per row. Identical repeated rows are collapsed. You can also use the original repository syntax `--motifs GCAA,ACAG` or repeated `--motif NAME=DNA` flags. The short strings below illustrate syntax only.

```bash
dnabert2-motif inject --out "$RUN" --motif probe=GCAA --motif control=ACAG
```

Each motif is scored independently on the **original** held-out sequences of **both** groups using the fine-tuned checkpoint. The model replaces the same number of bases as the motif length, preserving total length. For a window of length W and a motif of length M the default zero-based start is `(W - M) // 2`. Use `--motif-position 50` to specify a start. Supply a separate named motif if a reverse orientation is desired. Re-running with a different panel or position creates a separate results directory without retraining.

Read the following files in the printed `summary/motifs_<id>/` directory.

| Question | File | Interpretation |
| --- | --- | --- |
| Can the classifier distinguish the groups? | `metrics_summary.tsv` and `heldout_curves.pdf` | Mean held-out AUROC and average precision across fits. The chance reference is 0.5 for both on a balanced panel. |
| Which group shifts toward A? | `motif_by_group.tsv` and `motif_effects.pdf` | Mean paired change in P(A), split by the original input label. A positive value favors A. |
| How often does the predicted class change? | `motif_flip_summary.tsv` and `motif_flips.pdf` | A→B divides by original A calls. B→A divides by original B calls. An empty denominator yields NA. |
| Does the edit change separation? | `motif_discrimination.tsv` | Post-edit minus pre-edit AUROC, average precision, accuracy, sensitivity and specificity against the original group labels. |
| Which individual sequences changed? | `results/rep_001/motifs_<id>/paired.tsv.gz` under the run root | Original and edited scores, offset, label, calls and signed change for every sequence and motif. |

A shift toward A in both groups can leave AUROC unchanged. A large flip rate can reflect many scores close to 0.5. Inspect the continuous score changes as well. A sequence already carrying the exact motif at the chosen position stays in the comparison with `already_present=1`. These edits probe model behavior. They cannot establish a biological effect or the true label of an edited sequence. For specificity, compare user-supplied control sequences matched for length and composition at the same offsets.

## Fine-tuning, data preparation and evaluation

- **BED inputs.** Plain or gzip-compressed files with at least three columns, zero-based start and exclusive end. Additional columns, including strand, are ignored. Both groups use the same uncompressed, consistently wrapped reference FASTA in forward orientation. `--genome-build` is a user declaration. Optional `#genome-build=hg38` or `#assembly=hg38` headers must agree. No assembly conversion occurs. Pin the expected reference with `--reference-sha256` when available.
- **Centered windows.** The default width is 200 bp. The start is `(start + end) // 2 - width // 2`. Short BED regions gain flanking bases from the reference. Invalid coordinates, unknown contigs, out-of-bounds windows and non-ACGT windows are excluded. Tokenization fails visibly if the model limit is exceeded. No silent truncation occurs.
- **Disjoint groups and splits.** Exact sequences and reverse complements are deduplicated. Conflicting sequences are removed from both groups. In BED mode, overlap with the other group's valid intervals or centered windows excludes records on both sides. Within a draw, centered windows cannot overlap. Different splits are separated using the union of each source interval and its window. Touching endpoints are allowed. Related but distinct loci can still be correlated.
- **Resampling.** A balanced test set and validation set are fixed first. Each replicate draws the same number per group without replacement from the remaining eligible pool. Reuse between training draws is allowed. The estimates describe repeated fits on one shared test panel. Set `--replicates 25` for the full series. The model seed is the base seed plus the zero-based replicate index. Sampling, ordering and data-loader seeds are recorded separately.
- **Light fine-tuning.** The default fit updates all layers for one epoch using AdamW, a peak learning rate of 1e-5, batch sizes 8 and 16, gradient clipping at 1.0 and up to 50 warm-up steps. The learning-rate horizon defaults to the greater of 30 and the epoch limit. Only the requested epochs run. Use `--epochs 3` (alias `--max-epochs`) to allow three epochs, or add `--schedule-epochs 3` to decay over those three. Validation AUROC selects the best epoch, with default patience 5. The test set never selects a checkpoint.
- **Baselines.** `--baselines` adds logistic regression on standardized mean-pooled frozen DNABERT-2 embeddings and a separate logistic model on L1-normalized canonical 4-mer counts. Both use exactly the same training and test rows as fine-tuning. The motif analysis uses only the fine-tuned classifier.
- **Interpretation.** `metrics_by_run.tsv` lists each fit. Error bands and summary SDs describe variation across training draws, with NA for a single draw. `ensemble_benchmark.tsv` evaluates each model's per-locus mean score, counting each test locus once. Its one-sided AUROC check uses 999 seeded permutations of held-out labels after scoring and the plus-one correction. This assumes exchangeable labels and does not refit models. Treat the p-value as exploratory when loci are correlated, groups differ in ascertainment or many comparisons are examined. Match group construction and inspect GC content and other potential confounders before interpreting a signal.

## Resume, parallelize and audit

A local `train` call processes all prepared replicates and builds the summary. Reuse the original training flags when resuming. To run 25 draws on SLURM, freeze the splits in a fresh directory, then submit one task per draw. Use absolute paths for the study directory and motif table.

```bash
RUN=/absolute/path/to/motif_study_25
dnabert2-motif prepare --out "$RUN" --replicates 25 --seed 3729 \
  --group-a "$DATA/set_a.bed" --group-b "$DATA/set_b.bed" \
  --reference "$DATA/reference.fa" --genome-build hg38

sbatch --array=1-25%3 examples/train.sbatch "$RUN" --epochs 1 --baselines --motifs "$DATA/motifs.tsv"
# After all array jobs finish
dnabert2-motif summarize --out "$RUN" --motifs "$DATA/motifs.tsv"
```

Set your site's partition and time limit at submission. Match the array range to `--replicates`. For classification alone omit the motif argument in both commands. The summary requires every requested fit and the same panel and position. Use a fresh output directory to change the split plan or fitting settings. Completed fits are verified and reused. A failed fit restarts from the beginning of that replicate.

| Path under the run root | Contents |
| --- | --- |
| `data/groups.tsv`, `data/exclusions.tsv.gz` | Group mapping, usable counts and excluded line numbers with reasons |
| `data/manifest.json` | Input hashes, preprocessing settings, QC counts and draw seeds |
| `data/rep_001/` | Headered `sequence,label` training, validation and test CSVs. Training coordinates or record IDs appear in `train.regions.tsv.gz`. Shared test and validation maps are in `data/`. |
| `results/rep_001/fit/` | Checkpoint, held-out scores, metric tables, model revision, environment, seeds and training history |
| `results/rep_001/motifs_<id>/` | Paired edits and the repository-format `motif_results_flip_stats.csv` |
| `summary/classification/` or `summary/motifs_<id>/` | Offline `report.html`, combined tables and PNG, SVG and PDF plots. Each summary records its source manifests. |

Generated directories include a local ignore rule. **They contain extracted sequences and model weights.** Keep them private and outside the source tree. Budget about 450 MiB per fitted checkpoint. Preserve the manifests, source inputs and software environment for replay. Floating-point results can vary across software and hardware.

## Reuse a run from the earlier package

The command is now `dnabert2-motif`. Use a separate environment or update your job scripts to run the new command. The app accepts verified version 0.2.0 study directories created by `dnabert2-groups`. Leave those data directories in place. To generate an offline report from completed fits and paired scores, use `dnabert2-motif summarize --out "$RUN" --motifs "$DATA/motifs.tsv"` with the original panel and position. To try a new panel use `inject`. Keep the original data, manifests and saved weights together. Older pilot directories without these manifests use a different format.

## Use the existing Foundation Model Tools scripts

From the repository root, these commands consume one replicate directly. The root baseline also needs pandas in the environment. Its raw and scaled features, including optional GC content, differ from the canonical 4-mer benchmark above.

```bash
R="$RUN/results/rep_001/fit"
S="$RUN/data/rep_001"
python log_eval_results.py --json_path "$R/eval_results.json" \
  --csv_path "$RUN/summary_stats.csv" --run_name motif_study_rep_001
python run_logistic_baseline.py --train_csv "$S/train.csv" --test_csv "$S/test.csv" \
  --kmers 4 --dnabert_results "$R/eval_results.json" --output_csv "$RUN/baseline.csv"
```

The JSON exports macro precision, recall and F1 to match the existing comparison script. The detailed TSVs use group A as the positive class. The legacy `motif_results.csv` contains original test sequences, ground truth and prediction columns for the original and each distinct substituted string. Its companion `motif_results_flip_stats.csv` retains the seven existing columns and uses NA when a direction cannot be measured. Use `dnabert2-motif inject` to reload this module's state dictionary with its pinned backbone. The saved file is not a Hugging Face model directory.

To check integration from inside this subdirectory of a trusted clone, install the model extra and pandas, then run `DNABERT2_TEST_REPO=1 python -m unittest discover -s tests -p test_repository.py -v`. The check imports the original motif script and runs the original logger and baseline on synthetic data.

## Test the installation

From the package directory, run the offline tests or opt in to a small CPU training and checkpoint reload test. Tests generate random inputs in temporary directories.

```bash
python -m unittest discover -s tests -v
DNABERT2_TEST_MODEL=1 OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
```

To exercise the CLI locally with random data, use new temporary paths.

```bash
T=$(mktemp -d)
python examples/make_toy.py "$T/input"
dnabert2-motif run --group-a "$T/input/group_a.bed" --group-b "$T/input/group_b.bed" \
  --reference "$T/input/toy.fa" --genome-build toy1 --per-class 8 \
  --test-per-class 4 --dev-per-class 4 --out "$T/output" --device cpu \
  --motif example=GCAA --baselines
```

[CPU constraints](examples/constraints-cpu-py312.txt) list principal versions for Python 3.12. For GPU installations choose the PyTorch build for your hardware.

## Attribution

The code follows the Corradin Lab motif substitution convention and is distributed under the [MIT license](LICENSE). Model weights and genome data have separate terms.

- Qureshi et al. [Heterogeneous epigenetic variation converges on splicing dysregulation in opioid addiction](https://doi.org/10.64898/2025.12.20.25342745).
- Zhou et al. [DNABERT-2. Efficient Foundation Model and Benchmark for Multi-Species Genome](https://github.com/MAGICS-LAB/DNABERT_2). ICLR 2024.
