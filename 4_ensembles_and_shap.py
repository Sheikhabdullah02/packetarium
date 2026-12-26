# ============================================================
# File 4: Stacking Ensemble + SHAP + Cross-Dataset Comparison
# Includes: ROC, SHAP summary + bar plot, final comparison table
# Run: python 4_ensembles_and_shap.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import time
import os

from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_validate)
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report,
                             roc_curve, auc, confusion_matrix)
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42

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
    feature_names = feature_cols

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    return X_train, X_test, y_train, y_test, feature_names

def build_stacking():
    base_learners = [
        ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
        ("dt", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ("gb", GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE)),
    ]
    meta = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    return StackingClassifier(
        estimators=base_learners,
        final_estimator=meta,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
        passthrough=False,
    )

def build_voting():
    return VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
            ("dt", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ("gb", GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE)),
        ],
        voting="soft",
        n_jobs=-1,
    )

def evaluate(name, model, X_train, X_test, y_train, y_test):
    print(f"\nTraining {name}...")
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = round(time.time() - t0, 2)

    y_pred = model.predict(X_test)
    y_prob = (model.predict_proba(X_test)[:, 1]
              if hasattr(model, "predict_proba") else y_pred.astype(float))

    metrics = {
        "Accuracy":       round(accuracy_score(y_test, y_pred) * 100, 2),
        "Precision":      round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
        "Recall":         round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
        "F1-Score":       round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
        "Train Time (s)": train_time,
    }
    print(f"  {metrics}")
    print(f"\n  Report ({name}):")
    print(classification_report(y_test, y_pred,
                                target_names=["Normal","Attack"],
                                zero_division=0))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                xticklabels=["Normal","Attack"],
                yticklabels=["Normal","Attack"])
    plt.title(f"Confusion Matrix — {name}")
    plt.ylabel("Actual"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"cm_{name.replace(' ','_')}.png", dpi=150)
    plt.close()

    return metrics, y_prob, model

def plot_roc(all_probs, y_test):
    plt.figure(figsize=(8, 6))
    colors = ["#e63946","#457b9d","#2a9d8f"]
    for (name, y_prob), color in zip(all_probs.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2.5,
                 label=f"{name} (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlim([0, 1]); plt.ylim([0, 1.02])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves — Ensemble Models (NSL-KDD)", fontsize=13)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("roc_ensemble.png", dpi=150)
    plt.close()
    print("Saved: roc_ensemble.png")

def run_shap(model, X_test, feature_names, label="Stacking"):
    print(f"\nGenerating SHAP values for {label} (using RF base learner)...")

    if hasattr(model, "named_estimators_"):
        rf = model.named_estimators_["rf"]
    else:
        rf = model

    sample = X_test[:500]
    explainer   = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(sample)

    sv = shap_values[1] if isinstance(shap_values, list) else shap_values

    plt.figure()
    shap.summary_plot(sv, sample, feature_names=feature_names,
                      show=False, max_display=15)
    plt.title(f"SHAP Feature Importance — {label} (Attack Class)")
    plt.tight_layout()
    plt.savefig("shap_summary_dot.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: shap_summary_dot.png")

    plt.figure()
    shap.summary_plot(sv, sample, feature_names=feature_names,
                      plot_type="bar", show=False, max_display=15)
    plt.title(f"SHAP Mean |Value| — {label}")
    plt.tight_layout()
    plt.savefig("shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: shap_bar.png")

def plot_final_comparison():
    files = {
        "Classical ML (NSL-KDD)":  "results_classical_ml.csv",
        "Deep Learning (NSL-KDD)": "results_deep_learning.csv",
        "CICIDS2017":              "results_cicids2017.csv",
        "Ensemble (NSL-KDD)":      "results_ensemble.csv",
    }

    frames = []
    for label, fpath in files.items():
        if os.path.exists(fpath):
            df = pd.read_csv(fpath, index_col=0)
            df["Dataset/Type"] = label
            frames.append(df)

    if not frames:
        print("No result CSVs found — run all 4 scripts first.")
        return

    all_df = pd.concat(frames)
    f1_series = all_df["F1-Score"].sort_values(ascending=True)

    plt.figure(figsize=(10, 8))
    f1_series.plot(kind="barh", color="#457b9d")
    plt.xlabel("F1-Score (%)")
    plt.title("F1-Score Comparison — All Models & Datasets")
    plt.tight_layout()
    plt.savefig("final_master_comparison.png", dpi=150)
    plt.close()
    print("Saved: final_master_comparison.png")

def kfold_stacking(X_train, y_train):
    print("\nRunning 5-fold CV on Stacking Ensemble...")
    model = build_stacking()
    cv    = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(model, X_train, y_train, cv=cv,
                            scoring=["accuracy","precision","recall","f1"],
                            n_jobs=-1)
    print(f"  CV Accuracy:  {scores['test_accuracy'].mean()*100:.2f}% "
          f"± {scores['test_accuracy'].std()*100:.2f}%")
    print(f"  CV F1-Score:  {scores['test_f1'].mean()*100:.2f}% "
          f"± {scores['test_f1'].std()*100:.2f}%")
    return scores

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess()

    kfold_stacking(X_train, y_train)

    all_results = {}
    all_probs   = {}
    stacking_model = None

    for name, builder in [("Stacking Ensemble", build_stacking),
                           ("Voting Ensemble",   build_voting)]:
        model = builder()
        metrics, y_prob, fitted = evaluate(name, model, X_train, X_test, y_train, y_test)
        all_results[name] = metrics
        all_probs[name]   = y_prob
        if name == "Stacking Ensemble":
            stacking_model = fitted

    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    rf_metrics, rf_prob, rf_fitted = evaluate("Random Forest (base)", rf,
                                               X_train, X_test, y_train, y_test)
    all_results["Random Forest (base)"] = rf_metrics
    all_probs["Random Forest (base)"]   = rf_prob

    plot_roc(all_probs, y_test)

    run_shap(stacking_model, X_test, feature_names, label="Stacking Ensemble")

    results_df = pd.DataFrame(all_results).T
    print("\n\n===== ENSEMBLE RESULTS =====")
    print(results_df.to_string())
    results_df.to_csv("results_ensemble.csv")

    metric_cols = ["Accuracy","Precision","Recall","F1-Score"]
    results_df[metric_cols].plot(kind="bar", figsize=(9, 5), colormap="Set1")
    plt.title("Ensemble Comparison — NSL-KDD")
    plt.ylabel("Score (%)"); plt.xticks(rotation=15, ha="right")
    plt.ylim(90, 101); plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("ensemble_comparison.png", dpi=150)
    plt.close()
    print("Saved: ensemble_comparison.png")

    plot_final_comparison()

    print("\nAll done. SHAP plots, ROC, and results CSVs saved.")

    