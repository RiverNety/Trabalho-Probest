"""Gera histogramas e boxplots das medições do cliente 08 e servidor 05."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BASE = Path(__file__).resolve().parent
MEDICOES = {
    "download_throughput_bps": ("Taxa de download", "Mbps", 1e-6),
    "rtt_download_sec": ("RTT no download", "ms", 1000),
    "upload_throughput_bps": ("Taxa de upload", "Mbps", 1e-6),
    "rtt_upload_sec": ("RTT no upload", "ms", 1000),
    "packet_loss_percent": ("Perda de pacotes", "%", 1),
}


def gerar_graficos(caminho, titulo, saida):
    dados = pd.read_csv(caminho)
    fig, eixos = plt.subplots(len(MEDICOES), 2, figsize=(13, 18), layout="constrained")
    fig.suptitle(f"Medições — {titulo}", fontsize=16)

    for linha, (coluna, (nome, unidade, fator)) in enumerate(MEDICOES.items()):
        valores = pd.to_numeric(dados[coluna], errors="raise").dropna() * fator
        if valores.empty:
            raise ValueError(f"Sem valores válidos para {coluna} em {caminho}")
        histograma, boxplot = eixos[linha]
        histograma.hist(valores, bins="auto", color="#397cb4", edgecolor="white")
        histograma.set(title=f"{nome} — histograma", xlabel=unidade, ylabel="Frequência")
        boxplot.boxplot(valores, vert=False, showfliers=True)
        boxplot.set(title=f"{nome} — boxplot", xlabel=unidade, yticks=[])
        for eixo in (histograma, boxplot):
            eixo.grid(axis="x", alpha=0.25)

    fig.savefig(saida, dpi=160)
    plt.close(fig)
    print(f"Gráfico salvo em {saida}")


def main():
    gerar_graficos(BASE / "clientes" / "client08.csv", "Cliente 08", BASE / "graficos_client08.png")
    gerar_graficos(BASE / "servidores" / "server05.csv", "Servidor 05", BASE / "graficos_server05.png")
    gerar_graficos(BASE / "servidores" / "server07.csv", "Servidor 07", BASE / "graficos_server07.png")


if __name__ == "__main__":
    main()
