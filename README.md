# Packetarium: network intrusion detection on NSL-KDD and CICIDS2017

Ten ways to spot a network attack, compared on two public datasets, from a simple decision tree to an LSTM neural network.

![Accuracy of five classic models](results/figures/model_comparison_nslkdd.png)

## What I found

**On familiar attacks, the simple model won.** Random Forest beat the neural networks on NSL-KDD and trained far faster.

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

## The harder test

So I ran it again the hard way: learn from the official training file, then face the official test file, where 3,750 of the 22,544 connections are kinds of attack no model has seen.

![Every model loses accuracy on the official test](results/figures/familiar-vs-new.png)

| Model | Accuracy | Attacks caught | New kinds caught | False alarms |
|---|---|---|---|---|
| Neural network (MLP) | **82.0%** | **71%** | **53%** | 4.1% |
| Decision Tree | 80.3% | 69% | 47% | 4.8% |
| Random Forest | 78.0% | 64% | 29% | 2.8% |
| KNN | 76.9% | 65% | 45% | 7.0% |
| Naive Bayes | 56.5% | 24% | 13% | 0.6% |

**The order changes.** Random Forest wins when the attacks are familiar, but the neural network copes better with new ones. No model here is good enough to guard a network alone.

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
| `5_official_split.py` | The harder test, which mixes known and new attacks |
| `plot_official_split.py` | The chart comparing both tests |

Scripts 1 to 4 save their tables and charts in this folder. The saved ones are in `results/`.

The tests use made-up connections, so they need neither dataset:

```bash
python -m unittest
```

## Limits

- NSL-KDD is old, and its attacks do not look like today's traffic.
- The CICIDS2017 results cover one afternoon and one type of attack.
- Each model was trained once, so small gaps could be chance.
