# Regularized MLP for Network Intrusion Detection

### Reproducing a Research Paper on the UNSW-NB15 Dataset

A Deep Learning course project that re-implements a **Regularized Multi-Layer Perceptron (MLP)** proposed in a research paper and evaluates its performance on the **UNSW-NB15 Network Intrusion Detection Dataset**.

The project focuses on binary network traffic classification, distinguishing between:

- **Normal:** Legitimate network traffic.
- **Attack:** Malicious or suspicious network traffic.

---

## Research Paper

This project is based on the following research paper:

**Ismael (2026).** *Generalization-Aware Evaluation of a Regularized Multi-Layer Perceptron for Binary Network Intrusion Detection on NSL-KDD.*

- Journal: Ingenierie des Systemes d'Information
- Volume: 31(9)
- Pages: 3189–3199
- DOI: [10.18280/isi.310926](https://doi.org/10.18280/isi.310926)

The original MLP architecture is re-implemented and applied to a different dataset, UNSW-NB15, to evaluate its generalization and classification performance.

---

## Project Structure

```text
.
├── nids_mlp.py
├── requirements.txt
├── README.md
├── data/
│   ├── UNSW_NB15_training-set.csv
│   └── UNSW_NB15_testing-set.csv
├── results/
│   └── Generated evaluation results
└── report/
    └── Project report and presentation
```

---

## Dataset

**UNSW-NB15 Dataset**

The dataset is provided by the Australian Centre for Cyber Security (ACCS) at UNSW Canberra.

Download it from the official source:

[UNSW-NB15 Dataset – Official Website](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

Download the following two CSV files:

| File | Number of Records |
|---|---:|
| `UNSW_NB15_training-set.csv` | 175,341 |
| `UNSW_NB15_testing-set.csv` | 82,332 |

Place both files inside the `data/` directory before running the project.

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd <repository-folder>
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Download the required CSV files and place them in the `data/` directory.

### 5. Run the Project

```bash
python nids_mlp.py
```

---

## Methodology

The project follows a structured machine learning pipeline:

### 1. Data Preprocessing

- Removes `id`, `attack_cat`, and `label` from the input features to prevent target leakage.
- Removes duplicate records from the training dataset only.
- Keeps the official testing dataset unchanged.
- Uses a stratified 70% / 15% / 15% split of the training data for training, validation, and internal hold-out evaluation.

### 2. Feature Engineering

- Applies `StandardScaler` to numerical features.
- Applies `OneHotEncoder` to categorical features:
  - `proto`
  - `service`
  - `state`
- Fits preprocessing transformations on the training subset only to prevent data leakage.

### 3. Model Architecture

The main model reproduces the regularized MLP architecture described in the research paper.

| Component | Configuration |
|---|---|
| Hidden Layers | 256 → 128 → 64 → 32 |
| Batch Normalization | Enabled |
| Activation Function | LeakyReLU (0.3) |
| Dropout | 0.4 / 0.3 / 0.3 |
| L2 Regularization | 0.001 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 256 |
| Early Stopping | Enabled |
| Learning Rate Scheduler | ReduceLROnPlateau |
| Class Weights | Enabled |

A simple baseline model is also trained for performance comparison.

### 4. Model Training

- Trains both models using five different random seeds.
- Uses early stopping to reduce overfitting.
- Applies class weighting to handle class imbalance.
- Uses ReduceLROnPlateau to adjust the learning rate during training.

### 5. Model Evaluation

Both models are evaluated using:

- Internal hold-out dataset.
- Official UNSW-NB15 testing dataset.
- Multiple classification metrics.
- Classification reports.
- Confusion matrices.
- Training and validation learning curves.

A threshold sweep is also performed on the official test set to analyze classification performance at different decision thresholds.

---

## Configuration

The script supports the following environment variables:

| Variable | Default | Description |
|---|---|---|
| `DATA_DIR` | `data` | Dataset directory |
| `OUT_DIR` | `results` | Output directory |
| `SEEDS` | `42,1,2,3,4` | Random seeds |
| `EPOCHS` | `100` | Maximum training epochs |
| `DEDUP` | `1` | Enable or disable training data deduplication |

### Quick Test

To run a quick experiment with one seed and two epochs:

**Windows PowerShell:**

```powershell
$env:SEEDS="42"
$env:EPOCHS="2"
python nids_mlp.py
```

**Linux / macOS:**

```bash
SEEDS=42 EPOCHS=2 python nids_mlp.py
```

---

## Results

All generated outputs are saved automatically in the `results/` directory.

| File | Description |
|---|---|
| `summary_mean_std.csv` | Mean and standard deviation of evaluation metrics |
| `all_runs.csv` | Results of all experimental runs |
| `threshold_sweep_test.csv` | Performance across different classification thresholds |
| `class_report_*.txt` | Classification reports |
| `curves_*.png` | Training and validation curves |
| `cm_*.png` | Confusion matrix visualizations |
| `config.json` | Experiment configuration |

---

## Technologies Used

- Python
- Deep Learning
- Multi-Layer Perceptron (MLP)
- UNSW-NB15 Dataset
- Data Preprocessing
- Feature Engineering
- Model Evaluation
- Regularization Techniques


The objective is to reproduce an existing research approach, adapt it to a different network intrusion detection dataset, and investigate its classification performance and generalization capabilities.
