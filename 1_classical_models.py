# ============================================================
# File 1: Classical ML — NSL-KDD
# Includes: K-Fold CV, ROC Curves, Per-Class Metrics, Training Time
# Run: python 1_classical_models.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, auc, RocCurveDisplay)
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

ATTACK_MAP = {
    "normal": "Normal",
    "neptune":"DoS","back":"DoS","land":"DoS","pod":"DoS","smurf":"DoS",
    "teardrop":"DoS","mailbomb":"DoS","processtable":"DoS","udpstorm":"DoS",
    "apache2":"DoS","worm":"DoS",
    "ipsweep":"Probe","nmap":"Probe","portsweep":"Probe","satan":"Probe",
    "mscan":"Probe","saint":"Probe",
    "ftp_write":"R2L","guess_passwd":"R2L","imap":"R2L","multihop":"R2L",
    "phf":"R2L","spy":"R2L","warezclient":"R2L","warezmaster":"R2L",
    "sendmail":"R2L","named":"R2L","snmpgetattack":"R2L","snmpguess":"R2L",
    "xlock":"R2L","xsnoop":"R2L","httptunnel":"R2L",
    "buffer_overflow":"U2R","loadmodule":"U2R","perl":"U2R","rootkit":"U2R",
    "ps":"U2R","sqlattack":"U2R","xterm":"U2R",
}

# ── Load ──────────────────────────────────────────────────────
def load_data():
    train_df = pd.read_csv("KDDTrain+.txt", names=COLUMN_NAMES)
    test_df  = pd.read_csv("KDDTest+.txt",  names=COLUMN_NAMES)
    print(f"Train: {train_df.shape}  |  Test: {test_df.shape}")
    return train_df, test_df

# ── Preprocess ────────────────────────────────────────────────
def preprocess(train_df, test_df):
    df = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)

    # Binary label
    df["binary_label"] = df["label"].apply(lambda x: 0 if x.strip() == "normal" else 1)

    # Multi-class label (for per-class breakdown)
    df["attack_cat"] = df["label"].apply(lambda x: ATTACK_MAP.get(x.strip(), "Other"))

    for col in ["protocol_type", "service", "flag"]:
        df[col] = LabelEncoder().fit_transform(df[col])

    feature_cols = [c for c in df.columns
                    if c not in ("label","difficulty","binary_label","attack_cat")]

    X = df[feature_cols].values
    y = df["binary_label"].values
    y_multi = df["attack_cat"].to_numpy()
    feature_names = feature_cols

    X_train, X_test, y_train, y_test, ym_train, ym_test = train_test_split(
        X, y, y_multi, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    # Refit ym_train size to match after SMOTE (just for reference; SMOTE changes shape)
    print(f"After SMOTE — X_train: {X_train.shape}  X_test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, ym_test, feature_names

# ── Models ────────────────────────────────────────────────────
def get_models():
    return {
        "Random Forest":  RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        "Decision Tree":  DecisionTreeClassifier(random_state=RANDOM_STATE),
        "SVM (RBF)":      SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
        "KNN (k=5)":      KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Naive Bayes":    GaussianNB(),
    }

# ── K-Fold Cross Validation ───────────────────────────────────
def run_kfold(models, X_train, y_train):
    print("\n===== 5-FOLD CROSS VALIDATION =====")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results = {}

    for name, model in models.items():
        print(f"\nStarting {name}...")
        scores = cross_validate(model, X_train, y_train, cv=cv,
                                scoring=["accuracy","precision","recall","f1"],
                                n_jobs=-1)
        cv_results[name] = {
            "CV Accuracy":  round(scores["test_accuracy"].mean() * 100, 2),
            "CV Precision": round(scores["test_precision"].mean() * 100, 2),
            "CV Recall":    round(scores["test_recall"].mean() * 100, 2),
            "CV F1":        round(scores["test_f1"].mean() * 100, 2),
            "CV Std":       round(scores["test_f1"].std() * 100, 2),
        }
        print(f"  {name}: F1={cv_results[name]['CV F1']}% ± {cv_results[name]['CV Std']}%")

    cv_df = pd.DataFrame(cv_results).T
    cv_df.to_csv("results_kfold_cv.csv")
    print("Saved: results_kfold_cv.csv")
    return cv_df

# ── Train + Evaluate (hold-out test set) ─────────────────────
def evaluate_all(models, X_train, X_test, y_train, y_test, ym_test):
    results     = {}
    train_times = {}
    models_fit  = {}

    for name, model in models.items():
        print(f"\nTraining {name} on hold-out split...")
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = round(time.time() - t0, 2)
        train_times[name] = train_time

        t1 = time.time()
        y_pred = model.predict(X_test)
        infer_time = round(time.time() - t1, 4)

        results[name] = {
            "Accuracy":       round(accuracy_score(y_test, y_pred) * 100, 2),
            "Precision":      round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
            "Recall":         round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
            "F1-Score":       round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
            "Train Time (s)": train_time,
            "Infer Time (s)": infer_time,
        }

        print(f"  Acc: {results[name]['Accuracy']}%  F1: {results[name]['F1-Score']}%  "
              f"Train: {train_time}s  Infer: {infer_time}s")

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Normal","Attack"],
                    yticklabels=["Normal","Attack"])
        plt.title(f"Confusion Matrix — {name}")
        plt.ylabel("Actual"); plt.xlabel("Predicted")
        plt.tight_layout()
        safe = name.replace(" ","_").replace("(","").replace(")","").replace("=","")
        plt.savefig(f"cm_{safe}.png"); plt.close()

        # Per-class report (attack category breakdown)
        print(f"\n  Per-class report ({name}):")
        print(classification_report(y_test, y_pred,
                                    target_names=["Normal","Attack"],
                                    zero_division=0))

        models_fit[name] = model

    return results, models_fit, train_times

# ── ROC Curves ────────────────────────────────────────────────
def plot_roc_curves(models_fit, X_test, y_test):
    plt.figure(figsize=(9, 7))
    colors = ["#e63946","#457b9d","#2a9d8f","#e9c46a","#f4a261"]

    for (name, model), color in zip(models_fit.items(), colors):
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_score = model.decision_function(X_test)
        else:
            continue

        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f"{name} (AUC = {roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.02])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves — All Models (NSL-KDD)", fontsize=13)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("roc_curves_nslkdd.png", dpi=150)
    plt.show()
    print("Saved: roc_curves_nslkdd.png")

# ── Training Time Bar Chart ───────────────────────────────────
def plot_training_times(results):
    names  = list(results.keys())
    times  = [results[n]["Train Time (s)"] for n in names]

    plt.figure(figsize=(8, 5))
    bars = plt.barh(names, times, color="#457b9d", edgecolor="white")
    plt.bar_label(bars, fmt="%.2fs", padding=3, fontsize=10)
    plt.xlabel("Training Time (seconds)")
    plt.title("Model Training Time Comparison — NSL-KDD")
    plt.tight_layout()
    plt.savefig("training_times.png", dpi=150)
    plt.show()
    print("Saved: training_times.png")

# ── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    train_df, test_df = load_data()
    X_train, X_test, y_train, y_test, ym_test, feature_names = preprocess(train_df, test_df)

    models = get_models()

    # 1. K-Fold CV
    cv_df = run_kfold(models, X_train, y_train)

    # 2. Hold-out evaluation
    results, models_fit, train_times = evaluate_all(models, X_train, X_test, y_train, y_test, ym_test)

    # 3. ROC Curves
    plot_roc_curves(models_fit, X_test, y_test)

    # 4. Training time
    plot_training_times(results)

    # 5. Summary comparison chart
    results_df = pd.DataFrame(results).T
    print("\n\n===== FINAL HOLD-OUT RESULTS =====")
    print(results_df.to_string())
    results_df.to_csv("results_classical_ml.csv")

    metric_cols = ["Accuracy","Precision","Recall","F1-Score"]
    results_df[metric_cols].plot(kind="bar", figsize=(12, 6), colormap="Set2")
    plt.title("Model Comparison — NSL-KDD")
    plt.ylabel("Score (%)"); plt.xlabel("Model")
    plt.xticks(rotation=25, ha="right"); plt.ylim(80, 102)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("model_comparison_nslkdd.png", dpi=150)
    plt.show()
    print("\nAll done. Check saved PNG and CSV files.")
    