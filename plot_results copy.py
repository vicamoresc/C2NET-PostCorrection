import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

df = pd.read_csv("all_results.csv")

if not os.path.exists(f"./best5"):
    os.mkdir(f"./best5")

columns = [
    "Huber",
    "SVR",
    "MLP",
    "ElasticNet",
    "Lasso",
    "C2RCC Solo",
    "C2X Solo",
    "C2XC Solo"
]

for i, row in (df[df[df.columns[0]] == "RMSE"]).iterrows():
    fig, ax = plt.subplots()
    fig.set_size_inches(10, 6)
    
    plt.barh(columns, row.loc[columns])
    plt.gca().invert_yaxis()
    plt.title(row.iloc[1])
    fig.tight_layout()
    # plt.show()
    plt.savefig(f"./best5/{row.iloc[1]}.png")
    plt.savefig(f"./best5/{row.iloc[1]}.pdf")
    plt.close()
