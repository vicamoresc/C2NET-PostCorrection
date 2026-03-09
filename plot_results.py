import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

df = pd.read_csv("model_comparison_results.csv")

if not os.path.exists(f"./results"):
    os.mkdir(f"./results")

for i in df.columns:
    if i == df.columns[0]:
        continue

    fig, ax = plt.subplots()
    fig.set_size_inches(10, 6)
    plt.barh(df["Model"], df[i])
    plt.title(i)
    fig.tight_layout()
    plt.savefig(f"./results/{i}.png")
    plt.savefig(f"./results/{i}.pdf")
    plt.close()
