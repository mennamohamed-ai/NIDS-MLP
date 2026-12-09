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

