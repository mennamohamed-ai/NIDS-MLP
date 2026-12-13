# Regularized MLP for Network Intrusion Detection

### Reproducing a Research Paper on the UNSW-NB15 Dataset

A deep learning course project that re-implements a regularized Multi-Layer
Perceptron (MLP) from a research paper and evaluates it on the **UNSW-NB15
network intrusion detection dataset**, which is different from the paper's
NSL-KDD dataset.

The task is binary network-flow classification:

- **Normal (0):** legitimate network traffic.
- **Attack (1):** malicious or suspicious network traffic.

## Project at a glance

| Item | Details |
|---|---|
| Research task | Binary network intrusion detection |
| Paper dataset | NSL-KDD |
| Dataset used in this project | UNSW-NB15 |
| Main model | Regularized MLP: 256 → 128 → 64 → 32 → sigmoid |
| Baseline | Two-hidden-layer MLP |
| Demo | Streamlit |

## Research paper

**Citation:** Ismael, M. M. (2026). “Generalization-Aware Evaluation of a
Regularized Multi-Layer Perceptron for Binary Network Intrusion Detection on
NSL-KDD.” *Ingenierie des Systemes d'Information*, 31(9), 3189–3199.
[DOI: 10.18280/isi.310926](https://doi.org/10.18280/isi.310926) ·
[Paper PDF](paper/isi_31.09_26%20(1).pdf)

The paper trains and evaluates an MLP for binary intrusion detection using
NSL-KDD. On its official KDDTest+ split, it reports the following results over
five seeds:

| Metric | Paper result (mean ± std) |
|---|---:|
| Accuracy | 78.14 ± 0.46% |
| Precision | 92.37 ± 0.32% |
| Recall | 67.15 ± 0.81% |
| F1 | 77.76 ± 0.57% |
| ROC AUC | 0.8767 ± 0.0162 |

The paper also reports much higher results on its internal hold-out split.
The [project report](report/REPORT.md) discusses this generalization gap and
compares it with the results on UNSW-NB15.

## Dataset

The [UNSW-NB15 dataset](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
was created by the Australian Centre for Cyber Security (ACCS) at UNSW Canberra.
This project uses the original official training and testing CSV files:

| File | Original rows |
|---|---:|
| `UNSW_NB15_training-set.csv` | 175,341 |
| `UNSW_NB15_testing-set.csv` | 82,332 |

The CSV files are included in `data/`. The training file has 107,740 rows after
duplicate removal; the official test file is left unchanged. The binary target
is `label`; attack categories are combined into the `Attack` class.

## Installation and setup

### 1. Clone the repository

```bash
git clone https://github.com/mennamohamed-ai/NIDS-MLP.git
cd NIDS-MLP
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run training and evaluation

The dataset is included in `data/`. If it is not present in your checkout,
download the two CSV files from the official dataset link above and place them
in that directory.

```bash
python nids_mlp.py
```

The script trains both the paper-style MLP and the baseline. Generated results
are written to `results/`; the trained paper MLP and fitted preprocessor are
saved to `artifacts/`.

## Methodology

### Preprocessing and data split

- Remove `id`, `attack_cat`, and `label` from the model input; retain `label`
  separately as the target.
- Remove duplicate records from the training file only. Do not modify the
  official test file.
- Split the de-duplicated training data into training, validation, and
  internal hold-out sets using a stratified 70% / 15% / 15% split and seed 42.
- Fit preprocessing on the training subset only: `StandardScaler` for numeric
  columns and `OneHotEncoder` for `proto`, `service`, and `state`.
- Ignore unseen categories during transformation. The encoded input has 192
  features.
- Compute balanced class weights from the training labels using the paper's
  formula.

Split sizes after duplicate removal:

| Training | Validation | Internal hold-out | Official test |
|---:|---:|---:|---:|
| 75,418 | 16,161 | 16,161 | 82,332 |

### Model architecture and training settings

The paper-style model follows the paper's regularized MLP architecture:

```text
Input (192)
  -> Dense(256) -> BatchNorm -> LeakyReLU(0.3) -> Dropout(0.4)
  -> Dense(128) -> BatchNorm -> LeakyReLU(0.3) -> Dropout(0.3)
  -> Dense(64)  -> BatchNorm -> LeakyReLU(0.3) -> Dropout(0.3)
  -> Dense(32)  -> LeakyReLU(0.3)
  -> Dense(1, sigmoid)
```

L2 regularization (0.001) is applied to the hidden dense layers. A block
diagram is available here:

![Regularized MLP block diagram](mlp_192_to_sigmoid_block_diagram.png)

| Setting | Configuration |
|---|---|
| Loss | Binary cross-entropy |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 256 |
| Maximum epochs | 100 |
| Early stopping | Validation loss, patience 10, restore best weights |
| Learning-rate scheduler | ReduceLROnPlateau, factor 0.5, patience 5, minimum 0.00001 |
| Random seeds | 42, 1, 2, 3, 4 |
| Class weights | Balanced weights computed from the training split |

The baseline is a simple MLP with `Dense(64, ReLU)`, `Dense(32, ReLU)`, and a
sigmoid output. It uses the same split, preprocessing, optimizer, batch size,
class weights, callbacks, and seeds, without batch normalization, dropout, or
L2 regularization.

### Optional configuration

`nids_mlp.py` supports these environment variables:

| Variable | Default | Description |
|---|---|---|
| `DATA_DIR` | `data` | Directory containing the dataset CSV files |
| `OUT_DIR` | `results` | Directory for generated outputs |
| `SEEDS` | `42,1,2,3,4` | Comma-separated training seeds |
| `EPOCHS` | `100` | Maximum training epochs |
| `DEDUP` | `1` | Remove duplicate training rows when set to `1` |

Quick smoke run with one seed and two epochs:

```powershell
$env:SEEDS = "42"
$env:EPOCHS = "2"
python nids_mlp.py
```

```bash
SEEDS=42 EPOCHS=2 python nids_mlp.py
```

## Results

The following results are means ± standard deviations over five seeds. The
official test set is evaluated at threshold 0.5. Threshold selection is
analyzed on the validation set, not the test set.

| Model and split | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Paper MLP — KDDTest+ | 78.14 ± 0.46% | 92.37 ± 0.32% | 67.15 ± 0.81% | 77.76 ± 0.57% | 0.8767 ± 0.0162 |
| Paper MLP — paper internal hold-out | 99.43% | 99.45% | 99.50% | 99.47% | 0.9994 |
| Our MLP — UNSW-NB15 official test | 86.47 ± 0.47% | 81.14 ± 0.47% | 98.28 ± 0.36% | 88.89 ± 0.37% | 0.9776 ± 0.0025 |
| Baseline — UNSW-NB15 official test | 86.01 ± 0.22% | 80.91 ± 0.24% | 97.63 ± 0.25% | 88.49 ± 0.18% | 0.9776 ± 0.0009 |
| Our MLP — internal hold-out | 91.83 ± 0.04% | 91.03 ± 0.34% | 93.44 ± 0.46% | 92.22 ± 0.06% | 0.9809 ± 0.0001 |
| Baseline — internal hold-out | 92.23 ± 0.11% | 90.98 ± 0.19% | 94.36 ± 0.25% | 92.64 ± 0.11% | 0.9819 ± 0.0003 |

The paper results and project results come from different datasets, so this is
not a controlled same-dataset comparison. The report includes the discussion,
per-class metrics, confusion matrices, validation threshold sweep, and
limitations.

Generated outputs:

| File | Description |
|---|---|
| `results/summary_mean_std.csv` | Mean and standard deviation of evaluation metrics |
| `results/all_runs.csv` | Results for each model, seed, and evaluation split |
| `results/threshold_sweep_val.csv` | Validation performance at thresholds 0.1–0.9 |
| `results/class_report_*.txt` | Per-class classification reports |
| `results/curves_*.png` | Training and validation accuracy/loss curves |
| `results/cm_*.png` | Confusion matrix visualizations |
| `results/config.json` | Experiment seeds and hyperparameters |

## Streamlit demo

Train the models first to generate the saved model and preprocessor, then run:

```bash
streamlit run app.py
```

Upload a UNSW-NB15 CSV to view predictions and attack probabilities, adjust
the classification threshold, and download the results. If the uploaded CSV
includes binary `label` values, the app also displays evaluation metrics and
a confusion matrix.

## Project structure

```text
.
├── app.py
├── artifacts/
│   ├── paper_mlp.keras
│   └── preprocessor.joblib
├── data/
│   ├── UNSW_NB15_training-set.csv
│   └── UNSW_NB15_testing-set.csv
├── mlp_192_to_sigmoid_block_diagram.png
├── nids_mlp.py
├── paper/
│   └── isi_31.09_26 (1).pdf
├── report/
│   ├── NIDS_Project_Report.pdf
│   └── REPORT.md
├── requirements.txt
└── results/
```

