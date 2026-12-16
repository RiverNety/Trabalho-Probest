"""Gera gráficos de dispersão para o cliente 08 e o servidor 05."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BASE = Path(__file__).resolve().parent
MEDIDAS = {
    "download_throughput_bps": ("Download (Mbps)", 1e-6),
    "upload_throughput_bps": ("Upload (Mbps)", 1e-6),
    "rtt_download_sec": ("RTT no download (ms)", 1000),
    "rtt_upload_sec": ("RTT no upload (ms)", 1000),
    "packet_loss_percent": ("Perda de pacotes (%)", 1),
}
PARES = (
    ("rtt_download_sec", "download_throughput_bps"),
    ("rtt_upload_sec", "upload_throughput_bps"),
    ("packet_loss_percent", "download_throughput_bps"),
    ("packet_loss_percent", "upload_throughput_bps"),
    ("download_throughput_bps", "upload_throughput_bps"),
)


def gerar(caminho, titulo, grupo, saida):
    dados = pd.read_csv(caminho)
    for coluna, (_, fator) in MEDIDAS.items():
        dados[coluna] = pd.to_numeric(dados[coluna], errors="raise") * fator

    fig, eixos = plt.subplots(3, 2, figsize=(15, 17), layout="constrained")
    fig.suptitle(f"Gráficos de dispersão — {titulo}", fontsize=16)
    categorias = sorted(dados[grupo].dropna().unique())
    cores = plt.get_cmap("tab20")
    for eixo, (x, y) in zip(eixos.flat, PARES):
        for indice, categoria in enumerate(categorias):
            pontos = dados[dados[grupo] == categoria]
            eixo.scatter(pontos[x], pontos[y], s=18, alpha=0.6,
                         color=cores(indice % 20), label=categoria)
        eixo.set_xlabel(MEDIDAS[x][0])
        eixo.set_ylabel(MEDIDAS[y][0])
        eixo.grid(alpha=0.25)
    eixos.flat[-1].axis("off")
    handles, labels = eixos.flat[0].get_legend_handles_labels()
    eixos.flat[-1].legend(handles, labels, title="Servidor" if grupo == "server" else "Cliente",
                          loc="center", ncol=2, frameon=False)
    fig.savefig(saida, dpi=160)
    plt.close(fig)
    print(f"Gráficos salvos em {saida}")


def main():
    gerar(BASE / "clientes" / "client08.csv", "Cliente 08", "server", BASE / "scatter_client08.png")
    gerar(BASE / "servidores" / "server05.csv", "Servidor 05", "client", BASE / "scatter_server05.png")


if __name__ == "__main__":
    main()
