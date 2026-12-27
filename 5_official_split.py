"""The harder test: train on the official NSL-KDD training file, test on the official test file.

The test file holds attack types that never appear in training, so this shows
how each model copes with something new. Needs the same two files as script 1.
"""
import time

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

SEED = 42
WORDS, LABEL, DIFFICULTY = [1, 2, 3], 41, 42  # column positions in the raw files

MODELS = {
    "Random Forest": RandomForestClassifier(100, random_state=SEED, n_jobs=-1),
    "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    "KNN (k=5)": KNeighborsClassifier(5, n_jobs=-1),
    "Neural network (MLP)": MLPClassifier((128, 64), early_stopping=True, random_state=SEED),
    "Naive Bayes": GaussianNB(),
}


def main():
    train, test = (pd.read_csv(f"KDD{name}+.txt", header=None) for name in ("Train", "Test"))
    x, x_test = (d.drop(columns=[LABEL, DIFFICULTY]) for d in (train, test))
    y, y_test = (d[LABEL].ne("normal").astype(int) for d in (train, test))
    # Attack types that the models have never seen.
    new = ~test[LABEL].isin(train[LABEL])
    print(f"{len(train):,} to learn from, {len(test):,} to test on, {new.sum():,} of them new kinds of attack")

    rows = []
    for name, model in MODELS.items():
        # The scaler and encoder learn from the training file only.
        prepare = make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore", sparse_output=False), WORDS), remainder=MinMaxScaler())
        started = time.perf_counter()
        pipeline = make_pipeline(prepare, model).fit(x, y)
        seconds = time.perf_counter() - started
        guess = pipeline.predict(x_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, guess),
            "F1": f1_score(y_test, guess),
            "Attacks caught": recall_score(y_test, guess),
            "New attacks caught": guess[new].mean(),
            "False alarms": guess[y_test == 0].mean(),
            "Training seconds": seconds,
        })
        print(rows[-1])
    pd.DataFrame(rows).round(4).to_csv("results/results_official_split.csv", index=False)


if __name__ == "__main__":
    main()
