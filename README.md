# GenePairScan

**Predicting fusion-compatible plant gene pairs with DNABERT embeddings and a Siamese neural network**

GenePairScan is the command-line version of the GenePairScan tool of the [PlantFuse](http://223.31.159.15/PlantFuse/) database.

![GenePairScan workflow](docs/gps_workflow.png)

---

## Contents

- [Overview](#overview)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Input format](#input-format)
- [Output format](#output-format)
- [Models and thresholds](#models-and-thresholds)
- [Repository layout](#repository-layout)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [Contact](#contact)

---

## Overview

Conventional RNA-seq fusion callers frequently produce high false-positive rates and discordant predictions from the same sample, complicating candidate selection. To address this challenge, GenePairScan employs a Siamese neural network with DNABERT-derived sequence embeddings, trained on fusion and non-fusion gene pairs, to capture joint sequence signatures governing fusion formation. It evaluates user-submitted parental sequences to filter out sequencing artifacts and assign fusion-compatibility probability scores, prioritizing reliable fusion events for experimental validation.

**Key features**

- Takes two FASTA files (5′ partner genes and 3′ partner genes), paired by position
- One general model (**PlantFuse**, trained on all species) and **14 species-specific models**
- Each model has its own optimal decision threshold (can be overridden)
- Gene order-independent score: the probability is averaged over both orders (5′→3′ and 3′→5′)
- Plain CSV output, ready for filtering and ranking

## How it works

| Step | What happens |
|---|---|
| 1. Input | A Gene 1 (5′) and a Gene 2 (3′) sequence per pair |
| 2. Tokenization | Each sequence is split into overlapping 6-mers |
| 3. Encoding | The pre-trained **DNABERT-6** encoder turns each gene into a sequence embedding |
| 4. Siamese network | Both embeddings pass through branches with shared weights and are combined into a joint pair representation, then a classifier gives a probability. This is done for both gene orders and the two probabilities are averaged |
| 5. Prediction | Pairs with probability ≥ the model threshold are called **POSITIVE**, the rest **NEGATIVE** |

## Installation

GenePairScan runs on Linux and macOS with Python 3. A GPU is used if available, but it is not required.

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/GenePairScan.git
cd GenePairScan
```

### 2. Create the environment

With conda (recommended):

```bash
conda env create -f environment.yml
conda activate genepairscan
```

or with pip:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Get the trained models

The trained models are not stored in the git history because of their size. Download them into `Models/`:

```bash
bash scripts/download_models.sh
```

### 4. Get DNABERT-6 (optional)

If `--bert_path` points to the Hugging Face name `zhihan1996/DNA_bert_6`, the model is downloaded automatically on the first run. To work offline, download it once into `bert_model/`:

```bash
bash scripts/download_dnabert.sh
```

## Quick start

Run the example data (176 Arabidopsis gene pairs) with the general PlantFuse model:

```bash
python predict_fusion.py example/gene1.fa example/gene2.fa \
    --model GENERAL \
    --models_dir Models \
    --bert_path bert_model \
    --out_csv example_predictions.csv
```

Count the pairs predicted as fusion-compatible:

```bash
cut -d, -f9 example_predictions.csv | grep -c POSITIVE
```

Compare with the expected result in `example/expected_predictions.csv`.

## Usage

```
python predict_fusion.py GENE1_FASTA GENE2_FASTA [options]
```

| Argument | Description | Default |
|---|---|---|
| `GENE1_FASTA` | FASTA file of the 5′ partner genes (Gene 1) | required |
| `GENE2_FASTA` | FASTA file of the 3′ partner genes (Gene 2) | required |
| `--model` | Model code: `GENERAL` (PlantFuse) or a species code (see the table below) | `GENERAL` |
| `--threshold` | Probability cut-off for a POSITIVE call | optimal threshold of the model |
| `--models_dir` | Folder with the trained models | `Models` |
| `--bert_path` | Local DNABERT-6 folder or `zhihan1996/DNA_bert_6` | `bert_model` |
| `--out_csv` | Output CSV file | `predictions.csv` |

**Examples**

```bash
# rice-specific model
python predict_fusion.py rice_5p.fa rice_3p.fa --model OJ --out_csv rice_results.csv

# stricter cut-off than the optimal threshold
python predict_fusion.py g1.fa g2.fa --model GENERAL --threshold 0.8 --out_csv strict.csv
```

## Input format

Two FASTA files of DNA sequences. The pairs are matched **by position**: the first record of `GENE1_FASTA` is tested with the first record of `GENE2_FASTA`, the second with the second, and so on. Both files must contain the same number of records.

`example/gene1.fa`
```
>AT_1
ATGGCTTCAGAA...
>AT_2
ATGAGTGAAGCC...
```

`example/gene2.fa`
```
>AT_1
ATGAAGCTGGTC...
>AT_2
ATGGCGTCTCTT...
```

- Accepted characters: A, C, G, T, U, N and IUPAC ambiguity codes
- Each sequence must be at least 6 nt long
- Long genes take longer to embed. The web server accepts up to 200 pairs per run, but the CLI has no limit

## Output format

A CSV file with one row per gene pair:

| Column | Meaning |
|---|---|
| `Pair_Index` | Position of the pair in the input files |
| `Gene1_ID` | FASTA header of Gene 1 |
| `Gene2_ID` | FASTA header of Gene 2 |
| `Prob_Forward` | Probability for the order Gene 1 → Gene 2 |
| `Prob_Reverse` | Probability for the order Gene 2 → Gene 1 |
| `Prob_Symmetric` | Mean of both orders: **the fusion-compatibility score** |
| `Prediction` | `POSITIVE` if `Prob_Symmetric` ≥ threshold, else `NEGATIVE` |

The file also includes the model and threshold columns that `predict_fusion.py` writes.

## Models and thresholds

| Code | Model | Optimal threshold |
|---|---|---|
| `GENERAL` | **PlantFuse** (all species) | 0.517 |
| `AT` | *Arabidopsis thaliana* | 0.489 |
| `BD` | *Brachypodium distachyon* | 0.569 |
| `BR` | *Brassica rapa* | 0.436 |
| `CA` | *Cicer arietinum* | 0.484 |
| `GB` | *Gossypium barbadense* | 0.443 |
| `GH` | *Gossypium hirsutum* | 0.313 |
| `GM` | *Glycine max* | 0.511 |
| `HV` | *Hordeum vulgare* | 0.475 |
| `MT` | *Medicago truncatula* | 0.572 |
| `OJ` | *Oryza sativa* (japonica) | 0.488 |
| `SB` | *Sorghum bicolor* | 0.705 |
| `SI` | *Setaria italica* | 0.489 |
| `TA` | *Triticum aestivum* | 0.555 |
| `ZM` | *Zea mays* | 0.489 |

Use a species model when all pairs come from that species. For other plants, or mixed input, use `GENERAL`.

## Repository layout

```
GenePairScan/
├── README.md
├── LICENSE
├── environment.yml           conda environment
├── requirements.txt          pip requirements
├── predict_fusion.py         command-line tool
├── Models/                   trained models (downloaded, see Installation)
│   └── README.md
├── bert_model/               DNABERT-6 (optional local copy, downloaded)
├── example/
│   ├── gene1.fa              176 example 5′ genes
│   ├── gene2.fa              176 example 3′ genes
│   └── expected_predictions.csv
├── scripts/
│   ├── download_models.sh
│   ├── download_dnabert.sh
│   └── run_example.sh
└── docs/
    └── gps_workflow.png
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `Gene 1 has N sequences and Gene 2 has M` | Both FASTA files need the same number of records, in matching order |
| `No such file ... Models/...` | Run `bash scripts/download_models.sh`, or point `--models_dir` to the folder with the models |
| DNABERT download fails (no internet on the cluster) | Run `scripts/download_dnabert.sh` on a machine with internet and copy `bert_model/` over |
| Out of memory | Split the input into smaller files; very long genes use the most memory |
| Slow on CPU | Expected for long genes. A CUDA GPU is used automatically when PyTorch detects one |

## Citation

If you use GenePairScan, please cite:

> *PlantFuse: a comprehensive resource of fusion genes, transcripts and peptides in plants.* (citation details will be added on publication)

and the DNABERT model:

> Ji Y, Zhou Z, Liu H, Davuluri RV. DNABERT: pre-trained Bidirectional Encoder Representations from Transformers model for DNA-language in genome. *Bioinformatics* 37(15):2112–2120 (2021).

## Contact

sklab, National Institute of Plant Genome Research (NIPGR), New Delhi.
Please report problems through the [GitHub issues](../../issues) of this repository.
# GenePairScan
# GenePairScan
# GenePairScan
