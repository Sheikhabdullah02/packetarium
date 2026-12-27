"""Draws familiar against unseen attacks from the two results files."""
import matplotlib.pyplot as plt
import pandas as pd

easy = pd.read_csv("results/results_classical_ml.csv", index_col=0)["Accuracy"]
easy["Neural network (MLP)"] = pd.read_csv("results/results_deep_learning.csv", index_col=0)["Accuracy"]["MLP"]
hard = pd.read_csv("results/results_official_split.csv", index_col=0)["Accuracy"].mul(100).sort_values()

fig, ax = plt.subplots(figsize=(9, 5))
for y, name in enumerate(hard.index):
    ax.plot([hard[name], easy[name]], [y, y], color="#b8c4cc", lw=3, zorder=1)
    ax.text(hard[name] - 1.2, y, f"{hard[name]:.0f}%", ha="right", va="center")
    ax.text(easy[name] + 1.2, y, f"{easy[name]:.0f}%", va="center")
ax.scatter(easy[hard.index], range(len(hard)), s=110, color="#8796a3", label="Familiar attacks", zorder=2)
ax.scatter(hard, range(len(hard)), s=110, color="#0f7490", label="Official test, with new attacks", zorder=2)
ax.set_yticks(range(len(hard)), hard.index)
ax.set(xlim=(45, 107), xlabel="Accuracy (%)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1), ncols=2, frameon=False)
fig.savefig("results/figures/familiar-vs-new.png", dpi=150, bbox_inches="tight")
