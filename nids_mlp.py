"""
Re-implementation of the regularized MLP from Ismael (2026) on UNSW-NB15.
Paper: "Generalization-Aware Evaluation of a Regularized MLP for Binary NIDS on NSL-KDD".

"""
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
DATA_DIR = os.environ.get("DATA_DIR", "data")
OUT_DIR = os.environ.get("OUT_DIR", "results")
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,1,2,3,4").split(",")]
MAX_EPOCHS = int(os.environ.get("EPOCHS", "100"))       # paper: 100 (early stopping)
SPLIT_SEED = 42                                         # fixed split, like the paper's reference run
DEDUP_TRAIN = os.environ.get("DEDUP", "1") == "1"       # remove duplicate rows from the training file

BATCH_SIZE = 256            # paper
LR = 1e-3                   # paper
L2 = 1e-3                   # paper
LEAKY_ALPHA = 0.3           # paper

DROP_COLS = ["id", "attack_cat", "label"]   # attack_cat / label would leak the target
CAT_COLS = ["proto", "service", "state"]
THRESHOLDS = [0.1, 0.3, 0.5, 0.7, 0.9]

os.makedirs(OUT_DIR, exist_ok=True)

def load_data():
    train_full = pd.read_csv(os.path.join(DATA_DIR, "UNSW_NB15_training-set.csv"))
    test_off = pd.read_csv(os.path.join(DATA_DIR, "UNSW_NB15_testing-set.csv"))

    if DEDUP_TRAIN:
        # Duplicates inside the training file can land in both train and hold-out
        # after the random split, which inflates the internal score (leakage).
        # NSL-KDD (the paper's dataset) is already de-duplicated, so we do the same.
        feature_cols = [c for c in train_full.columns if c != "id"]
        before = len(train_full)
        train_full = train_full.drop_duplicates(subset=feature_cols).reset_index(drop=True)
        print(f"De-duplicated training file: {before} -> {len(train_full)} rows")
    # The official test file is NEVER modified.

    y_full = train_full["label"].values
    X_full = train_full.drop(columns=DROP_COLS)
    y_test = test_off["label"].values
    X_test = test_off.drop(columns=DROP_COLS)
    return X_full, y_full, X_test, y_test


def split_and_preprocess(X_full, y_full, X_test):
    # 70% train, 15% validation, 15% internal hold-out (stratified)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X_full, y_full, test_size=0.30, stratify=y_full, random_state=SPLIT_SEED)
    X_val, X_hold, y_val, y_hold = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SPLIT_SEED)

    num_cols = [c for c in X_tr.columns if c not in CAT_COLS]
    pre = ColumnTransformer(
        [("num", StandardScaler(), num_cols),
         # handle_unknown="ignore": the official test set has states (ACC, CLO) never seen in training
         ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)],
        sparse_threshold=0.0)                        # force dense output
    pre.fit(X_tr)                                    # fit on TRAIN ONLY
    f = lambda X: pre.transform(X).astype("float32")
    data = dict(X_tr=f(X_tr), y_tr=y_tr, X_val=f(X_val), y_val=y_val,
                X_hold=f(X_hold), y_hold=y_hold, X_test=f(X_test))
    print("Input dimension after encoding:", data["X_tr"].shape[1])
    print("Sizes  train/val/hold:", len(y_tr), len(y_val), len(y_hold))
    print("Attack ratio  train: %.3f  val: %.3f  hold: %.3f" %
          (y_tr.mean(), y_val.mean(), y_hold.mean()))
    return data, pre

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def build_paper_mlp(input_dim):
    """256-128-64-32 MLP. Dense(+L2) -> BN -> LeakyReLU -> Dropout (first 3 blocks)."""
    reg = lambda: regularizers.l2(L2)
    inp = keras.Input(shape=(input_dim,))
    x = inp
    for units, drop in [(256, 0.4), (128, 0.3), (64, 0.3)]:
        x = layers.Dense(units, kernel_regularizer=reg())(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(LEAKY_ALPHA)(x)
        x = layers.Dropout(drop)(x)
    x = layers.Dense(32, kernel_regularizer=reg())(x)    # 4th layer: no BN, no dropout
    x = layers.LeakyReLU(LEAKY_ALPHA)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name="paper_mlp")


def build_baseline(input_dim):
    """Simple MLP from the course: 2 hidden layers, ReLU, no BN / dropout / L2."""
    inp = keras.Input(shape=(input_dim,))
    x = layers.Dense(64, activation="relu")(inp)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name="baseline_mlp")

def train_model(builder, data, seed, class_weight):
    keras.utils.set_random_seed(seed)
    model = builder(data["X_tr"].shape[1])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LR),
                  loss="binary_crossentropy", metrics=["accuracy"])
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=5, min_lr=1e-5),
    ]
    hist = model.fit(data["X_tr"], data["y_tr"],
                     validation_data=(data["X_val"], data["y_val"]),
                     epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
                     class_weight=class_weight, callbacks=callbacks, verbose=0)
    return model, hist.history


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def metrics_at(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred),
                f1=f1_score(y, pred),
                auc=roc_auc_score(y, p),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

#karim
def plot_history(hist, name):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist["accuracy"], label="train"); ax[0].plot(hist["val_accuracy"], 
label="val")
    ax[0].set_title(f"{name}: accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist["loss"], label="train"); ax[1].plot(hist["val_loss"], label="val")
    ax[1].set_title(f"{name}: loss"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, f"curves_{name}.png"), dpi=150)
    plt.close(fig)
def plot_confusion(m, name, split):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred Normal", "Pred Attack"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual Normal", "Actual Attack"])
    ax.set_title(f"{name} on {split}")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, f"cm_{name}_{split}.png"), 
dpi=150)
    plt.close(fig)