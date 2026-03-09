import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import math

todos = pd.read_csv("model_comparison_results_todos.csv")
alange = pd.read_csv("model_comparison_results_alange.csv")
orellana = pd.read_csv("model_comparison_results_orellana.csv")
tentudia = pd.read_csv("model_comparison_results_tentudia.csv")
villar = pd.read_csv("model_comparison_results_villar.csv")
zujar = pd.read_csv("model_comparison_results_zujar.csv")

todos = todos.transpose()
todos['Embalse'] = 'Todos'

alange = alange.transpose()
alange['Embalse'] = 'Alange'

orellana = orellana.transpose()
orellana['Embalse'] = 'Orellana'

tentudia = tentudia.transpose()
tentudia['Embalse'] = 'Tentudía'

villar = villar.transpose()
villar['Embalse'] = 'Villar del Rey'

zujar = zujar.transpose()
zujar['Embalse'] = 'Zújar'

df = pd.concat([todos, alange[1:], orellana[1:], tentudia[1:], villar[1:], zujar[1:]])
header = df.iloc[0]
df = df.iloc[1:]
header.iloc[-1] = "Embalse"
df.columns = header

truncar = lambda x: math.trunc(1000 * float(x)) / 1000;

for col in df.columns[:-1]:
    df[col] = df[col].astype(float).round(3)

col = df.pop("Embalse")
df.insert(0, col.name, col)

print(df)

df.to_csv("all_results.csv")
df.to_csv("all_results_es.csv", sep=';', decimal=',')