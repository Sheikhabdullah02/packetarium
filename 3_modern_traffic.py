# ============================================================
# File 3: Classical ML + Deep Learning — CICIDS2017
# Includes: ROC Curves, Per-Class, Training Time, Multi-class breakdown
# Run: python 3_modern_traffic.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob, os, time

from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, auc)
from imblearn.over_sampling import SMOTE

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

RANDOM_STATE = 42
tf.random.set_seed(RANDOM_STATE)

# ── Load CICIDS2017 ───────────────────────────────────────────
def load_cicids(folder=".", pattern="*ISCX.csv"):
    csv_files = glob.glob(os.path.join(folder, pattern))
    if not csv_files:
        raise FileNotFoundError(f"No files matching '{pattern}' found in {folder}.")

    dfs = []
    for f in csv_files:
        print(f"Loading: {os.path.basename(f)}")
        df = pd.read_csv(f, encoding="utf-8", low_memory=False)
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)
    df.columns = df.columns.str.strip()
    print(f"\nTotal rows: {df.shape[0]:,}  |  Columns: {df.shape[1]}")
    return df

# ── Preprocess ────────────────────────────────────────────────
def preprocess_cicids(df):
    label_col = [c for c in df.columns if "label" in c.lower()][0]
    print(f"\nLabel column: '{label_col}'")

    # Clean labels
    df[label_col] = df[label_col].astype(str).str.strip()
    print("\nClass distribution:")
    print(df[label_col].value_counts())

    # Binary label
    df["binary_label"]  = (df[label_col] != "BENIGN").astype(int)

    # Multi-class label (keep original for breakdown)
    df["attack_cat"] = df[label_col]

    # Drop non-feature cols
    drop_cols = {label_col, "binary_label", "attack_cat",
                 "Flow ID", "Source IP", "Destination IP", "Timestamp"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols].copy()
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(0, inplace=True)
    X = X.select_dtypes(include=[np.number])

    y        = df["binary_label"].values
    y_multi  = df["attack_cat"].to_numpy()

    print(f"\nFeatures: {X.shape[1]}  |  Attack ratio: {y.mean()*100:.1f}%")

    X_train, X_test, y_train, y_test, ym_train, ym_test = train_test_split(
        X.values, y, y_multi,
        test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # SMOTE only if needed
    ratio = np.bincount(y_train)
    if min(ratio) / max(ratio) < 0.3:
        print("Applying SMOTE (class imbalance detected)...")
        smote = SMOTE(random_state=RANDOM_STATE)
        X_train, y_train = smote.fit_resample(X_train, y_train)

    print(f"X_train: {X_train.shape}  X_test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, ym_test, list(X.columns)

# ── Classical Models ──────────────────────────────────────────
def get_classical_models():
    return {
        "Random Forest":         RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting":     GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "Decision Tree":         DecisionTreeClassifier(random_state=RANDOM_STATE),
        "KNN (k=5)":             KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Naive Bayes":           GaussianNB(),
    }

# ── MLP for CICIDS ────────────────────────────────────────────
def build_cicids_mlp(input_dim):
    model = Sequential([
        Dense(256, activation="relu", input_shape=(input_dim,)),
        BatchNormalization(), Dropout(0.3),
        Dense(128, activation="relu"),
        BatchNormalization(), Dropout(0.3),
        Dense(64,  activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=Adam(1e-3),
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model

# ── Evaluate one model ────────────────────────────────────────
def evaluate_model(name, model, X_train, X_test, y_train, y_test,
                   is_keras=False):
    print(f"\nTraining {name}...")
    t0 = time.time()

    if is_keras:
        es = EarlyStopping(monitor="val_loss", patience=5,
                           restore_best_weights=True, verbose=0)
        model.fit(X_train, y_train, epochs=50, batch_size=512,
                  validation_split=0.1, callbacks=[es], verbose=1)
        train_time  = round(time.time() - t0, 2)
        t1 = time.time()
        y_prob = model.predict(X_test, verbose=0).flatten()
        infer_time = round(time.time() - t1, 4)
        y_pred = (y_prob >= 0.5).astype(int)
    else:
        model.fit(X_train, y_train)
        train_time  = round(time.time() - t0, 2)
        t1 = time.time()
        y_pred = model.predict(X_test)
        infer_time = round(time.time() - t1, 4)
        y_prob = (model.predict_proba(X_test)[:, 1]
                  if hasattr(model, "predict_proba") else y_pred.astype(float))

    metrics = {
        "Accuracy":       round(accuracy_score(y_test, y_pred) * 100, 2),
        "Precision":      round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
        "Recall":         round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
        "F1-Score":       round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
        "Train Time (s)": train_time,
        "Infer Time (s)": infer_time,
    }
    print(f"  Acc: {metrics['Accuracy']}%  F1: {metrics['F1-Score']}%  "
          f"Train: {train_time}s")

    print(f"\n  Per-class report ({name}):")
    print(classification_report(y_test, y_pred,
                                target_names=["BENIGN","ATTACK"],
                                zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=["BENIGN","ATTACK"],
                yticklabels=["BENIGN","ATTACK"])
    plt.title(f"CICIDS2017 — {name}")
    plt.ylabel("Actual"); plt.xlabel("Predicted")
    plt.tight_layout()
    safe = name.replace(" ","_").replace("(","").replace(")","").replace("=","")
    plt.savefig(f"cicids_cm_{safe}.png", dpi=150)
    plt.close()

    return metrics, y_prob

# ── ROC Curves ────────────────────────────────────────────────
def plot_roc(results_probs, y_test):
    plt.figure(figsize=(10, 7))
    colors = ["#e63946","#457b9d","#2a9d8f","#e9c46a","#f4a261","#a8dadc"]

    for (name, y_prob), color in zip(results_probs.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f"{name} (AUC = {roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.02])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves — All Models (CICIDS2017)", fontsize=13)
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("roc_curves_cicids2017.png", dpi=150)
    plt.show()
    print("Saved: roc_curves_cicids2017.png")

# ── Attack-type breakdown (multi-class) ───────────────────────
def plot_attack_breakdown(ym_test, y_pred_rf):
    df_eval = pd.DataFrame({"true_cat": ym_test, "pred_binary": y_pred_rf})
    df_eval["correct"] = (
        ((df_eval["true_cat"] == "BENIGN") & (df_eval["pred_binary"] == 0)) |
        ((df_eval["true_cat"] != "BENIGN") & (df_eval["pred_binary"] == 1))
    )
    breakdown = df_eval.groupby("true_cat")["correct"].mean().sort_values() * 100

    plt.figure(figsize=(10, 5))
    breakdown.plot(kind="barh", color="#457b9d", edgecolor="white")
    plt.xlabel("Detection Rate (%)")
    plt.title("Random Forest — Detection Rate by Attack Category (CICIDS2017)")
    plt.axvline(90, color="red", linestyle="--", linewidth=1, label="90% line")
    plt.legend()
    plt.tight_layout()
    plt.savefig("attack_breakdown_cicids.png", dpi=150)
    plt.show()
    print("Saved: attack_breakdown_cicids.png")
    print("\nDetection rate by attack type:")
    print(breakdown.to_string())

# ── Training time comparison ──────────────────────────────────
def plot_training_times(results):
    names = list(results.keys())
    times = [results[n]["Train Time (s)"] for n in names]
    plt.figure(figsize=(9, 5))
    bars = plt.barh(names, times, color="#2a9d8f", edgecolor="white")
    plt.bar_label(bars, fmt="%.2fs", padding=3, fontsize=10)
    plt.xlabel("Training Time (seconds)")
    plt.title("Model Training Time Comparison — CICIDS2017")
    plt.tight_layout()
    plt.savefig("cicids_training_times.png", dpi=150)
    plt.show()

# ── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_cicids()
    X_train, X_test, y_train, y_test, ym_test, feature_names = preprocess_cicids(df)

    all_results = {}
    all_probs   = {}
    rf_pred     = None

    # Classical ML
    for name, model in get_classical_models().items():
        metrics, y_prob = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        all_results[name] = metrics
        all_probs[name]   = y_prob
        if name == "Random Forest":
            # Save RF predictions for attack breakdown
            rf_pred = (y_prob >= 0.5).astype(int)

    # Deep Learning MLP
    mlp = build_cicids_mlp(X_train.shape[1])
    metrics_mlp, prob_mlp = evaluate_model("MLP (DL)", mlp, X_train, X_test,
                                            y_train, y_test, is_keras=True)
    all_results["MLP (DL)"] = metrics_mlp
    all_probs["MLP (DL)"]   = prob_mlp

    # ROC Curves (all models)
    plot_roc(all_probs, y_test)

    # Attack-type breakdown using RF
    if rf_pred is not None:
        plot_attack_breakdown(ym_test, rf_pred)

    # Training time chart
    plot_training_times(all_results)

    # Summary table
    results_df = pd.DataFrame(all_results).T
    print("\n\n===== CICIDS2017 FINAL RESULTS =====")
    print(results_df.to_string())
    results_df.to_csv("results_cicids2017.csv")

    metric_cols = ["Accuracy","Precision","Recall","F1-Score"]
    results_df[metric_cols].plot(kind="bar", figsize=(12, 6), colormap="Set3")
    plt.title("Model Comparison — CICIDS2017")
    plt.ylabel("Score (%)"); plt.xlabel("Model")
    plt.xticks(rotation=25, ha="right"); plt.ylim(70, 102)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("model_comparison_cicids.png", dpi=150)
    plt.show()
    print("\nAll done.")