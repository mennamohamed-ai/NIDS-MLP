# Report: Regularized MLP for Network Intrusion Detection (NSL-KDD paper -> UNSW-NB15)


## 1. The paper

- **Citation:** Ismael, M. M. (2026). Generalization-Aware Evaluation of a Regularized Multi-Layer Perceptron for Binary Network Intrusion Detection on NSL-KDD. Ingenierie des Systemes d'Information, 31(9), 3189-3199. https://doi.org/10.18280/isi.310926

- **Task:** binary network intrusion detection (Normal vs Attack) on connection-level tabular features.

- **Dataset:** NSL-KDD. KDDTrain+ 125,973 records, official KDDTest+ 22,544 records, 41 features -> 122 after one-hot encoding.

- **Model:** MLP 256-128-64-32 + sigmoid output (76,545 parameters). Blocks 1-3: Dense(L2 0.001) -> BatchNorm -> LeakyReLU(0.3) -> Dropout (0.4, 0.3, 0.3). Block 4: Dense(32, L2) -> LeakyReLU.

- **Training:** Binary Cross-Entropy (`binary_crossentropy`), Adam (lr 0.001), batch 256, max 100 epochs, early stopping (patience 10, restore best), ReduceLROnPlateau (x0.5, patience 5, min 1e-5), class weights w_c = n / (2 n_c).

- **Paper results (5 seeds, official KDDTest+):** Acc 78.14 +- 0.46, Precision 92.37 +- 0.32, Recall 67.15 +- 0.81, F1 77.76 +- 0.57, AUC 0.8767 +- 0.0162. Internal hold-out: Acc 99.43, Recall 99.50, AUC 0.9994.

- **Main message of the paper:** a large generalization gap (about 32 points of recall) between the internal split and the official test set; threshold tuning alone does not close it.

## 2. The new dataset: UNSW-NB15
- **Link:** https://research.unsw.edu.au/projects/unsw-nb15-dataset
- **Files used:** official training-set (175,341 rows) and testing-set (82,332 rows), 45 columns.
- **Classes (binary):** Normal (0) / Attack (1). Attack categories are merged, as in the paper.
- **After removing duplicate rows from the training file:** 107,740 rows.
- **Split:** train 75,418 / validation 16,161 / internal hold-out 16,161 (stratified 70/15/15, seed 42) / official test 82,332 (attack ratio 55.1%).

## 3. Preprocessing
- Removed `id`, `attack_cat`, `label` from the features (target leakage).
- Removed duplicates from the training file only; the official test file is untouched.
- One-hot encoding of `proto`, `service`, `state` (`handle_unknown="ignore"`: the test set has states ACC and CLO unseen in training).
- StandardScaler on numeric columns, fitted on the train part only. Input dimension: 192.
- Class weights computed from our train labels with the paper's formula.

## 4. The model
![Block diagram with layer sizes](../mlp_192_to_sigmoid_block_diagram.png)

| Hyperparameter | Paper | Ours |
|---|---|---|
| Optimizer / lr | Adam, 0.001 | same |
| Batch / max epochs | 256 / 100 | same |
| L2 / dropout | 0.001 / 0.4, 0.3, 0.3 | same |
| LeakyReLU alpha | 0.3 | same |
| Class weights | 1.0743 / 0.9353 | computed from our data |
| Input dim | 122 | 192 |
| Baseline | - | Dense64-ReLU, Dense32-ReLU, sigmoid, no BN/dropout/L2 |

Unspecified in the paper, so our choices: Keras default initializer; scaler applied to numeric columns only; no log transform.

## 5. Evaluation results

### Training and validation curves

![Paper MLP training and validation curves](../results/curves_paper_mlp.png)

![Baseline training and validation curves](../results/curves_baseline.png)


Mean over 5 seeds (42, 1, 2, 3, 4). 
| Model | Split | Acc (%) | Precision (%) | Recall (%) | F1 (%) | AUC |
|---|---|---|---|---|---|---|
| Paper MLP (NSL-KDD) | KDDTest+ | 78.14 +- 0.46 | 92.37 +- 0.32 | 67.15 +- 0.81 | 77.76 +- 0.57 | 0.8767 +- 0.0162 |
| Paper MLP (NSL-KDD) | internal hold-out | 99.43 | 99.45 | 99.50 | 99.47 | 0.9994 |
| **Our MLP** (UNSW-NB15) | official test | 86.47 +- 0.47 | 81.14 +- 0.47 | 98.28 +- 0.36 | 88.89 +- 0.37 | 0.9776 +- 0.0025 |
| **Our baseline** (UNSW-NB15) | official test | 86.01 +- 0.22 | 80.91 +- 0.24 | 97.63 +- 0.25 | 88.49 +- 0.18 | 0.9776 +- 0.0009 |
| Our MLP | internal hold-out | 91.83 +- 0.04 | 91.03 +- 0.34 | 93.44 +- 0.46 | 92.22 +- 0.06 | 0.9809 +- 0.0001 |
| Our baseline | internal hold-out | 92.23 +- 0.11 | 90.98 +- 0.19 | 94.36 +- 0.25 | 92.64 +- 0.11 | 0.9819 +- 0.0003 |



Per-Class Classification Official Test (`seed = 42`) at threshold (`0.5`):

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| Our MLP | Normal | 0.9697 | 0.7103 | 0.8200 | 37,000 |
| Our MLP | Attack | 0.8059 | 0.9819 | 0.8853 | 45,332 |
| Baseline | Normal | 0.9602 | 0.7145 | 0.8193 | 37,000 |
| Baseline | Attack | 0.8072 | 0.9758 | 0.8835 | 45,332 |

### Confusion matrices

![Paper MLP confusion matrices](../results/cm_paper_mlp_holdout.png)

![Paper MLP official test confusion matrix](../results/cm_paper_mlp_test.png)

![Baseline confusion matrices](../results/cm_baseline_holdout.png)

![Baseline official test confusion matrix](../results/cm_baseline_test.png)



Threshold sweep on the validation set (mean over 5 seeds) :

| Model | Threshold | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|
| Paper MLP | 0.1 | 0.8497 | 1.0000 | 0.9187 | 0.9083 |
| Paper MLP | 0.3 | 0.8552 | 0.9972 | 0.9207 | 0.9110 |
| Paper MLP | 0.5 | 0.9105 | 0.9384 | 0.9242 | 0.9203 |
| Paper MLP | 0.7 | 0.9623 | 0.8470 | 0.9010 | 0.9035 |
| Paper MLP | 0.9 | 0.9914 | 0.6821 | 0.8081 | 0.8321 |
| Baseline | 0.1 | 0.8506 | 0.9995 | 0.9191 | 0.9087 |
| Baseline | 0.3 | 0.8642 | 0.9915 | 0.9235 | 0.9149 |
| Baseline | 0.5 | 0.9121 | 0.9461 | 0.9288 | 0.9248 |
| Baseline | 0.7 | 0.9560 | 0.8728 | 0.9125 | 0.9132 |
| Baseline | 0.9 | 0.9875 | 0.7288 | 0.8386 | 0.8546 |



## 6. Discussion
1. **A generalization gap exists here too, but it has the opposite shape.** On UNSW-NB15 the MLP goes from 91.83% accuracy on the internal hold-out to 86.47% on the official test (-5.4 points). The paper's gap on NSL-KDD was much larger (99.43% -> 78.14%). The failure mode is also different: the paper lost *recall* (99.50% -> 67.15%, missed attacks) while precision stayed high; we see recall *rise* (93.44% -> 98.28%) and precision *fall* (91.03% -> 81.14%). The model catches almost every attack but flags about 29% of normal test flows as attacks (10,718 of 37,000; Normal recall 0.71 vs about 0.90 on the hold-out).

2. **Why the shape differs (hypothesis, not tested):** the class mix changes between UNSW-NB15's official files. In the original (non-de-duplicated) files, Normal is 31.9% of the training file but 44.9% of the test file, and Exploits falls from 19.0% to 13.5%. Our de-duplicated training pool is also close to balanced (51.8% attack), whereas the test file is Normal-heavier. The Normal traffic in the test file seems to look more "attack-like" to the model. We did not run a per-attack-family or per-subtype analysis, so this stays a hypothesis.

3. **MLP vs baseline: no clear benefit from the paper's regularization on this dataset.** On the test set the MLP is better by 0.46 points of accuracy and 0.40 points of F1, about one standard deviation, so this is weak evidence. On the internal hold-out the baseline is better (accuracy 92.23% vs 91.83%, a difference several times larger than the std). AUC on the test set is identical (0.9776). So BN + LeakyReLU + Dropout + L2 did not improve generalization here; this agrees with the paper's own caution that regularization does not guarantee better performance under shift.

4. **The paper MLP did not converge in 100 epochs.** It used all 100 epochs in all 5 seeds, while the baseline stopped early after 45-67 epochs. Its training curves are still improving at epoch 100, and training accuracy is below validation accuracy because dropout is active during training. With more epochs it might improve; we kept the paper's limit of 100 to stay faithful.

5. **Threshold:** on validation, F1 is highest among the tested thresholds at 0.5 for both the MLP (0.9242) and baseline (0.9288). At 0.9, precision rises (0.9914 MLP; 0.9875 baseline) while recall falls (0.6821; 0.7288). Threshold choice should reflect validation metrics and the costs of false alarms and missed attacks; the official test is evaluated at 0.5 only.

6. **Effect of de-duplication:** 39% of the training rows were duplicates. We removed them before splitting, as NSL-KDD already does, to stop identical rows appearing in both train and hold-out.

7. **Paper inconsistency:** Table 1 lists Normal 8,795 / Attack 10,101 for the 15% test split, which contradicts a stratified split of a 53.5%-Normal dataset; we used our own split.

8. **Limitations:** one dataset pair; binary target only; the official UNSW-NB15 test file itself contains duplicate rows (left untouched); no per-attack-family analysis; the paper's single-seed ablation and SMOTE comparison were not reproduced.

## 7. What each member did

| Member | Work |
|---|---|
| Menna Mohamed | Selected the UNSW-NB15 dataset, configured imports and hyperparameters, built the multi-seed execution pipeline, saved model artifacts, built the Streamlit demo app, and compiled the final report. |
| Menna Alaa | Implemented data loading, duplicate removal, stratified 70/15/15 splitting, numerical feature scaling, and categorical one-hot encoding. |
| Menna Said | Implemented the model training loop (`train_model`) with callbacks and the evaluation metrics computation (`metrics_at`). |
| Maha Taha | Selected the Paper, Built the regularized MLP architecture (`build_paper_mlp`) and the baseline MLP model (`build_baseline`). |
| Karim Mohamed | Implemented model evaluation visualization, generating training/validation curves and confusion matrices. |
