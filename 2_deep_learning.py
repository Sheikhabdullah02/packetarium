# ============================================================
# File 2: Deep Learning (MLP + LSTM) — NSL-KDD
# Includes: ROC Curves, Training Curves, Per-Class, Training Time
# Run: python 2_deep_learning.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, auc)
from imblearn.over_sampling import SMOTE

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM, Reshape, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

RANDOM_STATE = 42
tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

COLUMN_NAMES = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
    "num_compromised","root_shell","su_attempted","num_root",
    "num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate",
    "srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
    "diff_srv_rate","srv_diff_host_rate","dst_host_count",
    "dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
    "dst_host_serror_rate","dst_host_srv_serror_rate","dst_host_rerror_rate",
    "dst_host_srv_rerror_rate","label","difficulty",
]

# ── Load + Preprocess ─────────────────────────────────────────
def load_and_preprocess():
    train_df = pd.read_csv("KDDTrain+.txt", names=COLUMN_NAMES)
    test_df  = pd.read_csv("KDDTest+.txt",  names=COLUMN_NAMES)
    df = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)

    df["binary_label"] = df["label"].apply(lambda x: 0 if x.strip() == "normal" else 1)
    for col in ["protocol_type", "service", "flag"]:
        df[col] = LabelEncoder().fit_transform(df[col])

    feature_cols = [c for c in df.columns if c not in ("label","difficulty","binary_label")]
    X = df[feature_cols].values
    y = df["binary_label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    print(f"X_train: {X_train.shape}  X_test: {X_test.shape}")
    return X_train, X_test, y_train, y_test

# ── MLP Architecture ──────────────────────────────────────────
def build_mlp(input_dim):
    model = Sequential([
        Dense(256, activation="relu", input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.3),
        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=Adam(learning_rate=1e-3),
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    model.summary()
    return model

# ── LSTM Architecture ─────────────────────────────────────────
def build_lstm(input_dim):
    model = Sequential([
        Reshape((input_dim, 1), input_shape=(input_dim,)),
        LSTM(128, return_sequences=True),
        Dropout(0.3),
        LSTM(64, return_sequences=False),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=Adam(learning_rate=1e-3),
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    model.summary()
    return model

# ── Train ─────────────────────────────────────────────────────
def train_model(name, model, X_train, X_test, y_train, y_test):
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=7,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=3, verbose=1, min_lr=1e-6),
    ]

    print(f"\n{'='*50}")
    print(f"Training {name}...")
    t0 = time.time()

    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=512,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )

    train_time = round(time.time() - t0, 2)
    print(f"{name} training time: {train_time}s")
    return history, train_time

# ── Evaluate ──────────────────────────────────────────────────
def evaluate_model(name, model, X_test, y_test, history, train_time):
    t1 = time.time()
    y_pred_prob = model.predict(X_test, verbose=0).flatten()
    infer_time  = round(time.time() - t1, 4)
    y_pred      = (y_pred_prob >= 0.5).astype(int)

    metrics = {
        "Accuracy":       round(accuracy_score(y_test, y_pred) * 100, 2),
        "Precision":      round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
        "Recall":         round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
        "F1-Score":       round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
        "Train Time (s)": train_time,
        "Infer Time (s)": infer_time,
    }

    print(f"\n{name} Results:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    print(f"\n  Per-class report:")
    print(classification_report(y_test, y_pred,
                                target_names=["Normal","Attack"],
                                zero_division=0))

    # ── Confusion matrix ──────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                xticklabels=["Normal","Attack"],
                yticklabels=["Normal","Attack"])
    plt.title(f"Confusion Matrix — {name}")
    plt.ylabel("Actual"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"cm_{name.replace(' ','_')}.png", dpi=150)
    plt.close()

    # ── Training curves ───────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["loss"],     label="Train Loss", color="#e63946")
    axes[0].plot(history.history["val_loss"], label="Val Loss",   color="#457b9d")
    axes[0].set_title(f"{name} — Loss Curve")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(history.history["accuracy"],     label="Train Acc", color="#2a9d8f")
    axes[1].plot(history.history["val_accuracy"], label="Val Acc",   color="#e9c46a")
    axes[1].set_title(f"{name} — Accuracy Curve")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"training_curve_{name.replace(' ','_')}.png", dpi=150)
    plt.close()
    print(f"  Saved training curve: training_curve_{name.replace(' ','_')}.png")

    return metrics, y_pred_prob

# ── ROC Curves ────────────────────────────────────────────────
def plot_roc(names, probs, y_test):
    plt.figure(figsize=(8, 6))
    colors = ["#e63946", "#457b9d"]
    for name, y_score, color in zip(names, probs, colors):
        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2.5,
                 label=f"{name} (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.02])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves — Deep Learning Models (NSL-KDD)", fontsize=13)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("roc_curves_deep_learning.png", dpi=150)
    plt.show()
    print("Saved: roc_curves_deep_learning.png")

# ── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_preprocess()
    input_dim = X_train.shape[1]

    all_results = {}
    all_probs   = []
    all_names   = []

    # MLP
    mlp = build_mlp(input_dim)
    hist_mlp, tt_mlp = train_model("MLP", mlp, X_train, X_test, y_train, y_test)
    res_mlp, prob_mlp = evaluate_model("MLP", mlp, X_test, y_test, hist_mlp, tt_mlp)
    all_results["MLP"] = res_mlp
    all_probs.append(prob_mlp); all_names.append("MLP")

    # LSTM
    lstm = build_lstm(input_dim)
    hist_lstm, tt_lstm = train_model("LSTM", lstm, X_train, X_test, y_train, y_test)
    res_lstm, prob_lstm = evaluate_model("LSTM", lstm, X_test, y_test, hist_lstm, tt_lstm)
    all_results["LSTM"] = res_lstm
    all_probs.append(prob_lstm); all_names.append("LSTM")

    # ROC
    plot_roc(all_names, all_probs, y_test)

    # Summary
    results_df = pd.DataFrame(all_results).T
    print("\n\n===== DEEP LEARNING SUMMARY =====")
    print(results_df.to_string())
    results_df.to_csv("results_deep_learning.csv")

    # Comparison bar
    metric_cols = ["Accuracy","Precision","Recall","F1-Score"]
    results_df[metric_cols].plot(kind="bar", figsize=(8, 5), colormap="Set1")
    plt.title("MLP vs LSTM — NSL-KDD")
    plt.ylabel("Score (%)"); plt.xticks(rotation=0); plt.ylim(80, 102)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("dl_comparison.png", dpi=150)
    plt.show()
    print("\nAll done.")