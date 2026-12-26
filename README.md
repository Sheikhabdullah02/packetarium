# Packetarium

Ten ways to spot a network attack, compared on two public datasets, from a simple decision tree to an LSTM neural network.

![Accuracy of five classic models](results/figures/model_comparison_nslkdd.png)

## What I found

**The simple model won.** Random Forest beat the neural networks on NSL-KDD and trained far faster.

| Model on NSL-KDD | F1 | Training time |
|---|---|---|
| Random Forest | 99.4% | 12 seconds |
| Stacked ensemble | 99.4% | 4 minutes |
| Neural network (MLP) | 99.0% | 1.5 minutes |
| LSTM | 97.1% | 81 minutes |
| Naive Bayes | 86.5% | under 1 second |

## Read the scores with care

They are high partly because the test is easy:

- The official NSL-KDD training and test files were merged and split at random. The official test file contains attack types missing from training, and scores on it are usually much lower.
- The second dataset is one afternoon of CICIDS2017 with a single type of attack, which is why models reach almost 100%.
- The cross-validation scores include artificial samples, which makes them slightly optimistic.

The next step is to train on the official training file and test on the official test file.

## Run it

Put `KDDTrain+.txt`, `KDDTest+.txt` and the CICIDS2017 Friday afternoon DDoS file in this folder.

```bash
pip install -r requirements.txt
```

```bash
python 1_classical_models.py
```

| Script | Contents |
|---|---|
| `1_classical_models.py` | Five classic models |
| `2_deep_learning.py` | MLP and LSTM neural networks |
| `3_modern_traffic.py` | Six models on CICIDS2017 |
| `4_ensembles_and_shap.py` | Combined models, and which signals they use |
