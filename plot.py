import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import math

alange = pd.read_csv("resultados_alange.csv")
orellana = pd.read_csv("resultados_orellana.csv")
tentudia = pd.read_csv("resultados_tentudia.csv")
villar = pd.read_csv("resultados_villar.csv")
zujar = pd.read_csv("resultados_zujar.csv")

formulas = {
    "log_C2X": lambda c2rcc, c2x, c2xc: np.log10(1 + c2x),
    "log_C2XC_": lambda c2rcc, c2x, c2xc: np.log10(1 + c2xc),
    "sqrtof_C2RCC": lambda c2rcc, c2x, c2xc: np.sqrt(abs(c2rcc)),
    "C2X_to_C2RCC": lambda c2rcc, c2x, c2xc: c2x / (c2rcc + 1e-5),
    "C2XC_to_C2RCC": lambda c2rcc, c2x, c2xc: c2xc / (c2rcc + 1e-5),
    "C2XC_to_C2X": lambda c2rcc, c2x, c2xc: c2xc / (c2x + 1e-5),
    "C2X_times_C2RCC": lambda c2rcc, c2x, c2xc: c2x * c2rcc / 100,
    "C2XC_times_C2RCC": lambda c2rcc, c2x, c2xc: c2xc * c2rcc / 100,
    "C2RCC_squared": lambda c2rcc, c2x, c2xc: c2rcc ** 2,
    "C2RCC_times_log_C2X": lambda c2rcc, c2x, c2xc: c2rcc * np.log10(1 + c2x),
}

if not os.path.exists(f"./figures"):
    os.mkdir(f"./figures")


for df in [alange, orellana, tentudia, villar, zujar]:
    embalse = df['Embalse'][0]
    if not os.path.exists(f"./figures/{embalse}"):
        os.mkdir(f"./figures/{embalse}")

    fig, ax = plt.subplots()
    fig.set_size_inches(16, 10)

    plt.title(embalse, fontsize=48)

    ax.plot(df["Fecha"], df["Medicion"], label="Medicion", linewidth=2.0)
    ax.plot(df["Fecha"], df["C2RCC"], label="C2RCC", linewidth=2.0)
    ax.plot(df["Fecha"], df["C2X"], label="C2X", linewidth=2.0)
    ax.plot(df["Fecha"], df["C2XC"], label="C2XC", linewidth=2.0)
    plt.ylabel("Chl-a (mg/m^3)", fontsize=16)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=5, fontsize=16)

    fig.autofmt_xdate(rotation=60)
    plt.grid()
    
    fig.tight_layout()
    # plt.show() 
    plt.savefig(f"{embalse}.png")
    plt.savefig(f"{embalse}.pdf")
    plt.close()

    for key, val in formulas.items():
        fig, ax = plt.subplots()
        fig.set_size_inches(16, 10)

        plt.title(f"{embalse} {key}", fontsize=48)
        ax.plot(df["Fecha"], df["Medicion"], label="Medicion", linewidth=2.0)
        ax.plot(df["Fecha"], val(df["C2RCC"], df["C2X"], df["C2XC"]), label=key, linewidth=2.0)
        plt.ylabel("Chl-a (mg/m^3)", fontsize=16)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=5, fontsize=16)

        fig.autofmt_xdate(rotation=60)
        plt.grid()

        fig.tight_layout()
        # plt.show() 
        plt.savefig(f"./figures/{embalse}/{embalse}_{key}.png")
        plt.savefig(f"./figures/{embalse}/{embalse}_{key}.pdf")
        plt.close()

    fig, ax = plt.subplots()
    fig.set_size_inches(16, 10)

    plt.title(f"{embalse}", fontsize=48)
    ax.plot(df["Fecha"], df["Medicion"], label="Medicion", linewidth=2.0)
    ax.plot(df["Fecha"], df["C2RCC"], label="C2RCC", linewidth=2.0)
    ax.plot(df["Fecha"], df["C2X"], label="C2X", linewidth=2.0)
    ax.plot(df["Fecha"], df["C2XC"], label="C2XC", linewidth=2.0)
    for key, val in formulas.items():
        ax.plot(df["Fecha"], val(df["C2RCC"], df["C2X"], df["C2XC"]), label=key, linewidth=2.0)
    plt.ylabel("Chl-a (mg/m^3)", fontsize=16)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=5, fontsize=16)

    fig.autofmt_xdate(rotation=60)
    plt.grid()

    fig.tight_layout()
    # plt.show() 
    plt.savefig(f"./figures/{embalse}/{embalse}_all.png")
    plt.savefig(f"./figures/{embalse}/{embalse}_all.pdf")
    plt.close()


