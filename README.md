# Foundation Model Tools

A collection of computational tools for working with genomic foundation models, benchmarking DNA sequence classification, and investigating model predictions through *in silico* sequence perturbations. The toolkit supports both independent analyses with existing models and end-to-end workflows using user-defined genomic regions.

The repository is inspired by applications to regulatory variation and disease-associated epigenetic changes. Its tools can be used with other genomic sequence classification problems. No study-specific BED files, reference genomes or trained task-specific checkpoints are distributed.

## Tools at a glance

| Tool | Application |
| --- | --- |
| [DNABERT-2](https://github.com/MAGICS-LAB/DNABERT_2) | Pretrained sequence embeddings, full fine-tuning and parameter-efficient adaptation |
| [`run_motif_injection.py`](run_motif_injection.py) | Motif substitutions and directional prediction flips using an existing trained classifier |
| [`run_logistic_baseline.py`](run_logistic_baseline.py) | Sequence classification using k-mer frequencies and GC content |
| [`log_eval_results.py`](log_eval_results.py) | Evaluation metrics and run metadata across experiments |
| [Light fine-tuning and motif injection](light-finetuning-motif-injection/README.md) | Direct training and perturbation from user-supplied BED or FASTA groups, with held-out benchmarking |

Each tool can be used independently as appropriate. The integrated workflow additionally automates sequence preparation, training, evaluation and motif perturbation.

## Installation

Use Python 3.10 or newer in a dedicated environment. A compatible CUDA-enabled PyTorch installation is recommended for fine-tuning on an NVIDIA GPU.

```bash
git clone https://github.com/FatirQureshi/Foundation-Model-Tools.git
cd Foundation-Model-Tools

python3 -m venv "$HOME/.venvs/foundation-model-tools"
source "$HOME/.venvs/foundation-model-tools/bin/activate"
python -m pip install --upgrade pip
python -m pip install 'torch>=2.6,<3' 'transformers==4.44.2' einops safetensors
python -m pip install numpy pandas scikit-learn tqdm

python run_motif_injection.py --help
```

For GPU execution, install the PyTorch build appropriate for your hardware before installing the remaining dependencies. CPU execution is also supported, though slower.

The tools can use the pretrained [DNABERT-2-117M checkpoint](https://huggingface.co/zhihan1996/DNABERT-2-117M/tree/7bce263b15377fc15361f52cfab88f8b586abda0) on first use. The model uses custom code loaded with `trust_remote_code=True`. Review the model code before execution. On computing clusters, make the model cache accessible to your compute nodes.

## Working with DNABERT-2

DNABERT-2 is a pretrained genomic foundation model that uses byte-pair encoding (BPE) to represent DNA sequences. It can be used to extract fixed-dimensional embeddings or adapted to downstream sequence classification.

### Extract pretrained embeddings

The following example loads the pretrained backbone and mean-pools the sequence embeddings. Use the same pinned revision and approved model code as in the integrated workflow.

```python
import torch
from transformers import AutoTokenizer, AutoModel, BertConfig

model_id = "zhihan1996/DNABERT-2-117M"
revision = "7bce263b15377fc15361f52cfab88f8b586abda0"

tokenizer = AutoTokenizer.from_pretrained(
    model_id, revision=revision, trust_remote_code=True
)
config = BertConfig.from_pretrained(model_id, revision=revision)
model = AutoModel.from_pretrained(
    model_id, config=config, revision=revision, trust_remote_code=True
).eval()

dna = "ACGTAGCATCGGATCTATCTATCGACACTTGGTTATCGATCTACGAGCATCTCGTTAGC"
inputs = tokenizer(dna, return_tensors="pt")
with torch.no_grad():
    hidden_states = model(
        input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
    )[0]
    embedding_mean = hidden_states[0].mean(dim=0)

print(embedding_mean.shape)
```

### Full fine-tuning with the upstream training script

For users who prefer the original DNABERT-2 implementation, the upstream repository provides its own training code in `finetune/train.py`. Clone it separately and follow its installation instructions in a dedicated environment compatible with that checkout.

```bash
git clone https://github.com/MAGICS-LAB/DNABERT_2.git
python DNABERT_2/finetune/train.py --help
```

The original workflow can start from pre-extracted sequences with headered `train.csv`, `dev.csv` and `test.csv` files in one directory.

For single-sequence classification:

```csv
sequence,label
ACGTACGTACGT,0
TGCATGCATGCA,1
```

For upstream versions supporting sequence-pair classification:

```csv
sequence1,sequence2,label
ACGTACGT,TGCATGCA,0
```

Labels are integer class indices starting at 0. Keep the held-out test data distinct from training and validation.

An example of the original longer fine-tuning configuration is shown below. Run it from the directory containing the upstream clone in the compatible upstream environment. The parameters are version-dependent, so confirm the available flags with that checkout's help output before submission.

```bash
DATA_PATH=/path/to/csv_splits
OUTPUT_DIR=/path/to/results/dnabert2
MAX_LENGTH=512

python DNABERT_2/finetune/train.py \
    --model_name_or_path zhihan1996/DNABERT-2-117M \
    --data_path "$DATA_PATH" \
    --kmer -1 \
    --model_max_length "$MAX_LENGTH" \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 16 \
    --gradient_accumulation_steps 1 \
    --learning_rate 3e-5 \
    --num_train_epochs 25 \
    --fp16 \
    --evaluation_strategy steps \
    --save_steps 200 \
    --eval_steps 200 \
    --warmup_steps 50 \
    --run_name DNABERT2_run1 \
    --output_dir "$OUTPUT_DIR"
```

| Setting | Original example |
| --- | --- |
| Tokenization | BPE (`--kmer -1`) |
| Learning rate | 3e-5 |
| Training epochs | 25 |
| Train/evaluation batch size | 8 / 16 |
| Save/evaluation interval | 200 steps |
| Warm-up | 50 steps |
| Precision | FP16 on compatible GPUs |

Set the maximum token length based on actual tokenized lengths. The older example used 50 tokens for short windows, which can truncate some input sequences. Choose a supported length appropriate for the input and available GPU memory.

### SLURM execution

For cluster execution, save the training command in a shell script (for example, `slurm_finetune.sh`) preceded by these example SLURM directives and your environment activation. Adjust the GPU partition and resources to your institution's cluster.

```bash
#!/bin/bash
#SBATCH --job-name=dnabert2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=62G
#SBATCH --gres=gpu:1
#SBATCH --output=dnabert2-%j.out

set -euo pipefail
# Activate your upstream DNABERT-2 environment.
# Add the training command from above.
```

Submit the completed script with `sbatch --partition=YOUR_GPU_PARTITION slurm_finetune.sh`. GPU memory, precision modes and optional Triton/FlashAttention acceleration depend on the PyTorch, CUDA and model implementation versions. Follow the upstream installation instructions for acceleration libraries.

For evaluation, the upstream training workflow can write metrics such as accuracy, macro F1, macro precision, macro recall and MCC to an `eval_results.json` file. The standalone logger and logistic regression comparison utility described below accept this evaluation output.

### Parameter-efficient fine-tuning with LoRA

Low-Rank Adaptation (LoRA) provides an alternative to updating every model weight. For upstream versions or forks with PEFT/LoRA support, the originally documented configuration used:

```text
--use_lora True
--lora_r 8
--lora_alpha 32
--lora_dropout 0.05
--lora_target_modules "query,value"
```

These are example settings for a compatible implementation. Confirm that the installed trainer supports the LoRA flags and inspect the model's module names before selecting target layers. Some implementations use fused attention projections instead of separate query and value modules. Use a separate environment for the upstream or adapter workflow.

The standalone motif injection script can score a LoRA-adapted classifier once it has been exported as a compatible, complete Hugging Face classification model.

## Motif injection with an existing classifier

The [`run_motif_injection.py`](run_motif_injection.py) utility probes model sensitivity to short DNA sequences. It predicts every original sequence, substitutes each motif at a specified position and scores the modified sequences with the same model.

Use a headered CSV containing `sequence,label` and a compatible Hugging Face sequence-classification model directory.

```bash
python run_motif_injection.py \
    --input_csv /path/to/test.csv \
    --model_path /path/to/hf_classifier \
    --output_csv /path/to/motif_results.csv \
    --motifs ATCG,GCTA,TTAA \
    --motif_position 25
```

Omit `--motif_position` to use a centered substitution. Set `--batch_size` to control inference batch size (default 32). The script writes the original sequence, true label, original predicted class and modified predictions to `motif_results.csv`. A companion `motif_results_flip_stats.csv` reports the directional flips for each motif.

| Flip-summary column | Description |
| --- | --- |
| `Motif` | The substituted DNA string |
| `Total_1s`, `Total_0s` | Number of successfully scored sequences originally predicted as class 1 or 0 |
| `Flips_1_to_0`, `Flips_0_to_1` | Counts of original calls changing class |
| `FlipRate_1_to_0`, `FlipRate_0_to_1` | Directional proportion of original class calls that flip |

Check the original call counts when interpreting flip rates: the standalone script reports zero when a direction has no eligible original calls. An increased flip rate suggests that a motif alters the classifier's predictions. It is a model-based hypothesis rather than proof of regulatory activity.

This utility expects a compatible Hugging Face classifier and tokenizer. Users who have only genomic regions or sequences, and do not yet have a task-specific classifier, can use the integrated Python workflow described below.

## Integrated light fine-tuning and motif injection

The standalone motif injection tool assumes that a task-specific classifier already exists. The [integrated Python application](light-finetuning-motif-injection/README.md) provides a direct alternative: supply two groups of DNA sequences, let the application adapt the pretrained DNABERT-2 backbone to the classification task, and use the resulting model for motif injection. No previously fine-tuned classifier is required.

The default is one epoch of full-layer fine-tuning, with a configurable maximum number of epochs. The application can optionally benchmark the classifier against frozen DNABERT-2 embeddings and a canonical 4-mer logistic regression model.

| Stage | Description |
| --- | --- |
| Prepare | Extract centered sequences from BED and FASTA inputs, perform quality control and reserve held-out data. |
| Fine-tune | Adapt the pretrained model to the two groups. |
| Benchmark | Evaluate discrimination on held-out data. |
| Inject | Score paired original and motif-modified test sequences. |
| Report | Produce plots, per-sequence results and audit records. |

The integrated application uses its own saved model format. Use its `inject` command to reload models trained with this workflow.

### Install the integrated application

In the repository root, with the Python environment activated, run:

```bash
python -m pip install './light-finetuning-motif-injection[model]'
dnabert2-motif --help
```

### Prepare input data

#### Genomic regions

Provide a BED file for each group. The first three columns should contain the chromosome, zero-based start and exclusive end, respectively. Additional columns are permitted.

Example `group_a.bed`:

```text
chr1	100000	100150
chr1	250000	250420
```

Example `group_b.bed`:

```text
chr1	500000	500120
chr2	750000	750360
```

Use tab-separated BED files and an uncompressed reference FASTA matching the coordinates of both groups. Declare the assembly with `--genome-build` (e.g., `hg38`, `hg19` or `mm10`). No coordinate conversion is performed.

The workflow uses the midpoint of each interval to extract a fixed-width sequence from the reference genome. The default is 200 bp, irrespective of the original interval length. Invalid coordinates, ambiguous sequences and duplicate sequences are excluded.

Group A is assigned label 1 and group B label 0. Choose group A as the class of interest.

#### Motif panel

Create a tab-separated file named `motifs.tsv`, with the following two columns:

```text
MotifSequence	Motif
GCAA	example_1
ACAG	example_2
```

Replace these illustrative sequences with the motifs of interest. Each entry specifies one DNA string and a unique motif name. Identical repeated entries are collapsed. Users may also supply length- and composition-matched control motifs to help assess motif specificity.

### Run the integrated workflow

Run the following command from the repository root after activating the environment. Replace the input and output paths with your own.

```bash
DATA=/path/to/inputs
RUN=/path/to/results/motif-study

dnabert2-motif run \
    --group-a "$DATA/group_a.bed" --name-a "Group A" \
    --group-b "$DATA/group_b.bed" --name-b "Group B" \
    --reference "$DATA/reference.fa" --genome-build hg38 \
    --per-class 10000 --dev-per-class 150 --test-per-class 1000 \
    --epochs 1 --replicates 1 --seed 3729 \
    --baselines --motifs "$DATA/motifs.tsv" \
    --out "$RUN"
```

This command performs the entire workflow, including fitting the optional frozen-embedding and 4-mer regression baselines. Motif injection is performed with the fine-tuned model.

#### Training parameters

| Parameter | Default | Purpose |
| --- | --- | --- |
| `--width` | 200 | Sequence length in base pairs |
| `--per-class` | 10000 | Training sequences per group |
| `--dev-per-class` | 150 | Validation sequences per group |
| `--test-per-class` | 1000 | Held-out test sequences per group |
| `--epochs` | 1 | Maximum number of fine-tuning epochs |
| `--replicates` | 1 | Number of independently sampled training draws |
| `--seed` | 3729 | Base seed for reproducibility |
| `--baselines` | Optional | Include frozen DNABERT-2 and canonical 4-mer logistic regression |
| `--motif-position` | Centered | Optional zero-based motif substitution position |

The default uses AdamW (peak learning rate 1e-5), batch sizes of 8 for training and 16 for evaluation, and the longer learning-rate schedule used in the one-epoch pilot. Set `--epochs` to change the training limit or `--schedule-epochs` to change the learning-rate horizon. Validation AUROC selects the best epoch.

The defaults require at least 11,150 eligible sequences per group. For smaller datasets, reduce all three quotas, for example `--per-class 500 --dev-per-class 50 --test-per-class 100`.

For repeated training and inference, use `--replicates 25`. Each replicate draws a new balanced training set from the eligible pool while retaining common validation and test panels. Training samples may be reused across replicates, and each draw is without replacement.

For classification alone, omit the motif table or use `--skip-injection`.

#### Starting with existing sequences

The workflow also accepts two FASTA files directly:

```bash
dnabert2-motif run --format fasta \
    --group-a "$DATA/group_a.fa" --group-b "$DATA/group_b.fa" \
    --width 200 --per-class 500 --dev-per-class 50 --test-per-class 100 \
    --epochs 1 --baselines --motifs "$DATA/motifs.tsv" \
    --out "${RUN}_fasta"
```

In this mode, longer sequences are center-cropped and short or ambiguous records are excluded. Exact sequence and reverse-complement duplicates are checked. Use BED mode when genomic interval separation must also be verified.

### Assess classification and motif effects

Open the `report.html` path printed upon completion. The report includes held-out classification results and separate summaries of the effects of each introduced motif.

| Analysis | Output | Interpretation |
| --- | --- | --- |
| Classification benchmark | `heldout_curves.pdf`, `metrics_summary.tsv` | ROC and precision–recall curves, AUROC, average precision and other classification metrics |
| Motif-induced score changes | `motif_effects.pdf`, `motif_by_group.tsv` | Paired change in the predicted score for group A, stratified by the original class |
| Changes in predicted class | `motif_flips.pdf`, `motif_flip_summary.tsv` | Fraction of original group A predictions that flip to B, and vice versa |
| Changes in class discrimination | `motif_discrimination.tsv` | Differences between pre- and post-injection classification metrics |
| Individual sequence effects | `paired.tsv.gz` | Original scores, modified scores, labels, edit positions and score changes for every motif and sequence |

The motif analysis replaces bases at a defined position and preserves the total sequence length. Every motif is evaluated independently using a fresh copy of each original held-out sequence. The same fitted model scores both original and modified sequences.

Positive changes in the group A score indicate that the model has shifted toward predicting group A. A change in the proportion of positive calls can reflect the placement of the classification threshold, so continuous scores and changes in AUROC should also be examined. The scores are model estimates under a balanced classification design and should not be interpreted as calibrated population probabilities.

Motif injection is an *in silico* perturbation of model behavior. The results can motivate biological hypotheses, but do not establish transcription factor binding, regulatory activity or a causal biological effect. The original sequence labels are retained when evaluating post-injection discrimination.

#### Test additional motifs with an existing model

Once the classifier has been fitted, new motif panels can be evaluated without repeating model training.

```bash
dnabert2-motif inject --out "$RUN" --motifs "$DATA/additional_motifs.tsv"
```

Individual motifs can also be supplied on the command line:

```bash
dnabert2-motif inject --out "$RUN" --motif example=GCAA
```

### Reproducibility and outputs

Input hashes, preprocessing settings, QC exclusions, training draws, random seeds, software information and model checkpoints are recorded. BED mode checks separation of the training, validation and test intervals. Sequence identity checks include reverse complements.

The shared held-out panels allow direct comparison across repeated fits. Variation across replicates describes differences across training draws rather than independent test cohorts.

| Directory under `$RUN` | Contents |
| --- | --- |
| `data/` | Input manifest, QC report, split files and seed records |
| `results/rep_001/fit/` | Fine-tuned checkpoint, training history and held-out predictions |
| `results/rep_001/motifs_<id>/` | Per-sequence motif effects and flip statistics |
| `summary/motifs_<id>/` | Combined metrics, figures and offline HTML report |

Keep the manifests and original inputs to reproduce the analysis. Generated sequences and checkpoints may be large or sensitive, so store them outside the Git repository.

For parallel SLURM submissions, resuming completed fits, detailed parameter definitions and synthetic installation tests, see the [complete workflow guide](light-finetuning-motif-injection/README.md).

## Logistic regression baselines

The [`run_logistic_baseline.py`](run_logistic_baseline.py) utility provides classical sequence-classification benchmarks based on k-mer relative frequencies and optional GC content. It evaluates unscaled and z-score-standardized features, with vocabulary learned from training sequences. Supply headered `sequence,label` CSVs.

```bash
python run_logistic_baseline.py \
    --train_csv data/train.csv --test_csv data/test.csv \
    --kmers 3,4,6 \
    --output_csv results/baseline_results.csv
```

To compare with an existing DNABERT-2 classifier, add `--dnabert_results /path/to/eval_results.json`. Use the same held-out observations for a fair comparison. The comparison table includes accuracy, macro F1, macro precision, macro recall and Matthews correlation coefficient (MCC).

| Argument | Default | Purpose |
| --- | --- | --- |
| `--kmers` | `3,4,6` | Comma-separated k-mer lengths |
| `--no_gc` | False | Exclude GC-content feature |
| `--C` | 1.0 | Inverse regularization strength |
| `--max_iter` | 1000 | Maximum solver iterations |
| `--dnabert_results` | None | Optional classifier evaluation JSON |

For the original 4-mer baseline, set `--kmers 4`. This standalone utility's features differ from the canonical normalized 4-mer baseline used by the integrated workflow.

## Logging evaluation results

The [`log_eval_results.py`](log_eval_results.py) utility collects evaluation metrics across experiments, replacing the original fixed-path `JSON_LOGGER.py`.

```bash
python log_eval_results.py \
    --json_path output/dnabert2/results/DNABERT2_run1/eval_results.json \
    --csv_path SUMMARY_STATS.csv \
    --run_name DNABERT2_run1 \
    --extra "epochs=25,lr=3e-5,dataset=example"
```

The logger creates or appends to the tracking CSV. Keep the same metadata keys across runs to maintain a consistent table.

## License

The repository is distributed under the [MIT license](LICENSE). Pretrained model weights and genome references are governed by their respective terms.

## Citation

If you use the **motif injection analysis** from this repository, please cite:

```bibtex
@article{qureshi2025opioid,
    author  = {Qureshi, Fatir and Apere, Chesna and Okeke, Chidera and
               Kassim, Bibi S. and Iskhakova, Marina and Sallari, Richard and
               Chakraborty, Maharshi and Morgan, Laura and Barnard, Zia and
               Luna, Xochitl and Madden, Megan and Rotti, Pavanna G. and
               Hoang, An and Ramcharan, Hannah K. and Quach, Bryan and
               Willis, Caryn and Maher, Brion S. and Mash, Deborah and
               Scacheri, Peter C. and Johnson, Eric O. and Akbarian, Schahram
               and Corradin, Olivia},
    title   = {Heterogeneous epigenetic variation converges on splicing
               dysregulation in opioid addiction},
    journal = {medRxiv},
    year    = {2025},
    doi     = {10.64898/2025.12.20.25342745},
    url     = {https://www.medrxiv.org/content/10.64898/2025.12.20.25342745v1}
}
```

If you use **DNABERT-2** in your work, please also cite:

```bibtex
@article{zhou2023dnabert2,
    author  = {Zhou, Zhihan and Ji, Yanrong and Li, Weijian and Dutta, Pratik
               and Davuluri, Ramana and Liu, Han},
    title   = {DNABERT-2: Efficient Foundation Model and Benchmark for
               Multi-Species Genome},
    journal = {ICLR},
    year    = {2024}
}
```
