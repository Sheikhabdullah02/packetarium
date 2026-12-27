"""Uses made-up connections, so neither dataset is needed."""
import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

classical = importlib.import_module("1_classical_models")
official = importlib.import_module("5_official_split")


def connections(labels, seed=0):
    """src_bytes is high for attacks; the difficulty column would give the answer away."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.random((len(labels), 43)), columns=classical.COLUMN_NAMES)
    df["protocol_type"], df["service"], df["flag"] = rng.choice(["tcp", "udp"], len(df)), "http", "SF"
    df["label"] = labels
    df["src_bytes"] += 5 * df["label"].ne("normal")
    df["difficulty"] = df["label"].ne("normal").astype(int)
    return df


class Packetarium(unittest.TestCase):
    def test_preparation(self):
        train, test = connections(["normal"] * 160 + ["neptune"] * 40), connections(["normal"] * 40 + ["satan"] * 10, 1)
        x, x_test, y, y_test, kinds, names = classical.preprocess(train, test)
        self.assertFalse({"label", "difficulty", "binary_label", "attack_cat"} & set(names))
        self.assertEqual(len(names), 41)
        self.assertEqual(np.bincount(y).tolist(), [160, 160])  # artificial samples balance the training data
        self.assertEqual(np.bincount(y_test).tolist(), [40, 10])  # and never reach the test data
        self.assertAlmostEqual(x.min(), 0)
        self.assertAlmostEqual(x.max(), 1)
        self.assertTrue(((kinds == "Normal") == (y_test == 0)).all())

    def test_official_split_counts_only_unseen_attacks_as_new(self):
        train = connections(["normal"] * 50 + ["neptune"] * 50)
        test = connections(["normal"] * 20 + ["neptune"] * 10 + ["mscan"] * 10, 1)
        test.loc[test["label"] == "mscan", "src_bytes"] = 0  # looks harmless, so it is missed
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            try:
                os.chdir(folder)
                Path("results").mkdir()
                train.to_csv("KDDTrain+.txt", header=False, index=False)
                test.to_csv("KDDTest+.txt", header=False, index=False)
                with patch.object(official, "MODELS", {"Tree": DecisionTreeClassifier(random_state=0)}):
                    official.main()
                row = pd.read_csv("results/results_official_split.csv").iloc[0]
            finally:
                os.chdir(here)
        self.assertEqual((row["Attacks caught"], row["New attacks caught"], row["False alarms"]), (0.5, 0, 0))
        self.assertEqual(row["Accuracy"], 0.75)


if __name__ == "__main__":
    unittest.main()
