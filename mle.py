"""Etapa 3.2: estimativas MLE e diagnósticos para client08 e server05.

Execute: python mle.py
Dependências: numpy, pandas, scipy e matplotlib.
Os resultados são gravados em resultados_mle/.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


BASE = Path(__file__).resolve().parent
SAIDA = BASE / "resultados_mle"
GRUPOS = {
    "client08": BASE / "clientes" / "client08.csv",
    "server05": BASE / "servidores" / "server05.csv",
}
PACOTES = 1000  # Hipótese do enunciado, não uma contagem observada.
VARIAVEIS = {
    "rtt_download_sec": ("RTT download", "s", "normal"),
    "rtt_upload_sec": ("RTT upload", "s", "normal"),
    "download_throughput_bps": ("Throughput download", "Mbps", "gama"),
    "upload_throughput_bps": ("Throughput upload", "Mbps", "gama"),
    "packet_loss_percent": ("Perda de pacotes", "%", "binomial"),
}


def ajustar(serie, modelo):
    """Retorna dados válidos, distribuição ajustada, parâmetros e exclusões."""
    valores = pd.to_numeric(serie, errors="coerce").to_numpy(dtype=float)
    valido = np.isfinite(valores)
    if modelo == "gama":
        valido &= valores > 0
    elif modelo == "binomial":
        valido &= (valores >= 0) & (valores <= 100)
    else:
        valido &= valores >= 0
    dados = valores[valido]
    excluidos = len(valores) - len(dados)
    if len(dados) < 2:
        raise ValueError("São necessárias pelo menos duas observações válidas.")

    if modelo == "normal":
        mu = dados.mean()
        variancia = np.mean((dados - mu) ** 2)  # MLE: divisor n
        if variancia <= 0:
            raise ValueError("A variância é zero; não há ajuste Normal não degenerado.")
        dist = stats.norm(loc=mu, scale=np.sqrt(variancia))
        parametros = {"mu_s": mu, "variancia_s2": variancia}
    elif modelo == "gama":
        # Escala em Mbps melhora a estabilidade numérica; loc=0 fixa o suporte.
        dados = dados / 1e6
        forma, _, escala = stats.gamma.fit(dados, floc=0)
        taxa_mbps = 1 / escala
        dist = stats.gamma(a=forma, loc=0, scale=escala)
        parametros = {"forma_k": forma, "taxa_por_Mbps": taxa_mbps,
                      "taxa_por_bps": taxa_mbps / 1e6}
    else:
        # Arredondamento à contagem inteira mais próxima para cada observação.
        perdas = np.floor(dados / 100 * PACOTES + 0.5).astype(int)
        p = perdas.sum() / (len(perdas) * PACOTES)
        dados = perdas / PACOTES * 100
        dist = stats.binom(n=PACOTES, p=p)
        parametros = {"p": p, "pacotes_por_observacao": PACOTES,
                      "perdas_estimadas": perdas.sum()}
    return dados, dist, parametros, excluidos


def desenhar(dados, dist, modelo, titulo, unidade, destino):
    fig, (ax, qq) = plt.subplots(1, 2, figsize=(12, 4.8))
    if modelo == "binomial":
        # Histograma e massa usam a mesma grade discreta, em fração percentual.
        contagens = np.rint(dados * PACOTES / 100).astype(int)
        frequencias = np.bincount(contagens, minlength=PACOTES + 1) / len(dados)
        eixo = np.arange(PACOTES + 1)
        ax.bar(eixo * 100 / PACOTES, frequencias, width=100 / PACOTES,
               alpha=0.55, label="Frequência observada")
        ax.plot(eixo * 100 / PACOTES, dist.pmf(eixo), color="tab:orange", label="Massa binomial ajustada")
        ax.set_ylabel("Frequência relativa / probabilidade")
        # Limita o eixo à faixa observada; a escala 0-100% escondia as barras.
        ax.set_xlim(-0.5, 1.05 * max(np.max(dados), dist.ppf(0.9999) * 100 / PACOTES))
        teoricos = dist.ppf((np.arange(len(dados)) + 0.5) / len(dados)) * 100 / PACOTES
    else:
        ax.hist(dados, bins="auto", density=True, alpha=0.6, label="Dados")
        limite = max(np.max(dados), dist.ppf(0.999))
        inicio = max(0, np.min(dados)) if modelo == "gama" else min(np.min(dados), dist.ppf(0.001))
        eixo = np.linspace(inicio, limite, 600)
        ax.plot(eixo, dist.pdf(eixo), label="Densidade ajustada")
        ax.set_ylabel("Densidade")
        teoricos = dist.ppf((np.arange(len(dados)) + 0.5) / len(dados))
    ax.set_xlabel(f"{titulo} ({unidade})")
    ax.legend()
    qq.scatter(teoricos, np.sort(dados), s=8, alpha=0.45)
    extremos = [min(teoricos.min(), dados.min()), max(teoricos.max(), dados.max())]
    qq.plot(extremos, extremos, "r--", label="Referência: y = x")
    qq.set_xlabel(f"Quantis teóricos ({unidade})")
    qq.set_ylabel(f"Quantis observados ({unidade})")
    qq.set_title("Gráfico QQ")
    qq.legend()
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)


def main():
    SAIDA.mkdir(exist_ok=True)
    resultados = []
    for grupo, caminho in GRUPOS.items():
        tabela = pd.read_csv(caminho)
        for coluna, (titulo, unidade, modelo) in VARIAVEIS.items():
            dados, dist, parametros, excluidos = ajustar(tabela[coluna], modelo)
            resultado = {"grupo": grupo, "variavel": coluna, "modelo": modelo,
                         "n_valido": len(dados), "n_excluido": excluidos, **parametros}
            resultados.append(resultado)
            desenhar(dados, dist, modelo, f"{grupo} — {titulo}", unidade,
                     SAIDA / f"{grupo}_{coluna}.png")
            print(f"{grupo} | {coluna} | n={len(dados)} | excluídos={excluidos} | {parametros}")
    pd.DataFrame(resultados).to_csv(SAIDA / "estimativas_mle.csv", index=False)
    linhas = []
    for resultado in resultados:
        modelo = resultado["modelo"]
        if modelo == "normal":
            estimativas = (f"μ = {resultado['mu_s']:.6g} s; "
                           f"σ² = {resultado['variancia_s2']:.6g} s²")
        elif modelo == "gama":
            estimativas = (f"k = {resultado['forma_k']:.6g}; "
                           f"β = {resultado['taxa_por_Mbps']:.6g} por Mbps")
        else:
            estimativas = (f"p = {resultado['p']:.6g} "
                           f"({resultado['p'] * 100:.4g}%)")
        linhas.append({"Grupo": resultado["grupo"], "Variável": resultado["variavel"],
                       "Modelo": modelo.capitalize(), "n": resultado["n_valido"],
                       "Estimativas MLE": estimativas})
    tabela = pd.DataFrame(linhas)
    tabela.to_csv(SAIDA / "tabela_estimativas_mle.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.axis("off")
    tabela_visual = ax.table(cellText=tabela.values, colLabels=tabela.columns,
                             cellLoc="left", loc="center",
                             colWidths=[0.1, 0.27, 0.1, 0.06, 0.47])
    tabela_visual.auto_set_font_size(False)
    tabela_visual.set_fontsize(9)
    tabela_visual.scale(1, 1.6)
    ax.set_title("Estimativas de máxima verossimilhança", fontsize=14, pad=15)
    fig.tight_layout()
    fig.savefig(SAIDA / "tabela_estimativas_mle.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nResultados salvos em: {SAIDA}")


if __name__ == "__main__":
    main()
