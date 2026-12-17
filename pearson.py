"""Calcula a correlação de Pearson dos pares usados em scatter.py."""

from pathlib import Path

import pandas as pd

from scatter import PARES

BASE = Path(__file__).resolve().parent
SAIDA = BASE / "pearson.txt"
ARQUIVOS = (
    ("Cliente 08", BASE / "clientes" / "client08.csv"),
    ("Servidor 05", BASE / "servidores" / "server05.csv"),
)


def main():
    linhas = ["Coeficientes de correlação de Pearson", ""]
    for titulo, caminho in ARQUIVOS:
        dados = pd.read_csv(caminho)
        linhas.append(titulo)
        for x, y in PARES:
            valores = dados[[x, y]].apply(pd.to_numeric, errors="raise").dropna()
            n = len(valores)
            if n < 2 or valores[x].nunique() < 2 or valores[y].nunique() < 2:
                resultado = "indefinido (dados insuficientes ou variável constante)"
            else:
                resultado = f"{valores[x].corr(valores[y], method='pearson'):.6f}"
            linhas.append(f"  {x} x {y}: {resultado} (n={n})")
        linhas.append("")
    SAIDA.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(f"Resultados salvos em {SAIDA}")


if __name__ == "__main__":
    main()
