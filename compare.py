import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("compare.csv")

for metric in ["train_loss", "test_accuracy"]:
    plt.figure(figsize=(8, 5))
    for act in df["activation"].unique():
        sub = df[df["activation"] == act]
        plt.plot(sub["epoch"], sub[metric], marker="o", label=act)
    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.title(f"{metric} vs Epoch")
    plt.legend()
    plt.grid(True)
    plt.show()