# Regularized MLP for Network Intrusion Detection: NSL-KDD paper re-implemented on UNSW-NB15

Course project (Deep Learning). We re-implement the regularized MLP from
Ismael (2026), "Generalization-Aware Evaluation of a Regularized Multi-Layer Perceptron for
Binary Network Intrusion Detection on NSL-KDD", *Ingenierie des Systemes d'Information* 31(9), 3189-3199,
https://doi.org/10.18280/isi.310926, and apply it to **UNSW-NB15** (binary: Normal vs Attack).

## Repository layout
```
.
├── nids_mlp.py          # full pipeline (data, models, training, evaluation, plots)
├── requirements.txt
├── README.md
├── data/                # put the CSV files here (see below)
├── results/             # created by the script
└── report/              # report + presentation
```

## Data
Download from the UNSW-NB15 page (https://research.unsw.edu.au/projects/unsw-nb15-dataset),
"training-set" and "testing-set" CSV files, and place them in `data/`:
- `UNSW_NB15_training-set.csv`  (175,341 rows)
- `UNSW_NB15_testing-set.csv`   (82,332 rows)

## How to run
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python nids_mlp.py
```
Optional environment variables: `DATA_DIR` (default `data`), `OUT_DIR` (default `results`),
`SEEDS` (default `42,1,2,3,4`), `EPOCHS` (default `100`), `DEDUP` (default `1`).
Quick test: `SEEDS=42 EPOCHS=2 python nids_mlp.py` (on Windows PowerShell: `$env:SEEDS="42"; $env:EPOCHS="2"; python nids_mlp.py`).

## What the script does
1. Drops `id`, `attack_cat`, `label` from the features (`attack_cat` and `label` leak the target).
2. Removes duplicate rows from the training file only (the official test file is untouched).
3. Stratified 70/15/15 split of the training file into train / validation / internal hold-out (seed 42).
4. Fits StandardScaler (numeric) and OneHotEncoder (`proto`, `service`, `state`) on the train part only.
5. Trains the paper's MLP (256-128-64-32, BN, LeakyReLU 0.3, Dropout 0.4/0.3/0.3, L2 1e-3, Adam 1e-3,
   batch 256, early stopping, ReduceLROnPlateau, class weights) and a simple baseline, for 5 seeds.
6. Evaluates on the internal hold-out and the official test set; threshold sweep on the official test set.

## Outputs (in `results/`)
`summary_mean_std.csv`, `all_runs.csv`, `threshold_sweep_test.csv`, `class_report_*.txt`,
`curves_*.png`, `cm_*.png`, `config.json`.

## Team contributions
| Member | Contribution |
|---|---|
| ... | ... |
