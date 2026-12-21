"""Gera estatísticas das medições separadas por cliente e servidor."""

from pathlib import Path

import pandas as pd


BASE = Path(__file__).resolve().parent
SAIDA = BASE / "estatisticas.txt"
COLUNAS = (
    "download_throughput_bps",
    "rtt_download_sec",
    "upload_throughput_bps",
    "rtt_upload_sec",
    "packet_loss_percent",
)


def main():
    arquivos = [(grupo, arquivo) for grupo in ("clientes", "servidores")
                for arquivo in sorted((BASE / grupo).glob("*.csv"))]
    if not arquivos:
        raise FileNotFoundError("Nenhum CSV encontrado nas pastas clientes e servidores. Execute split.py primeiro.")

    partes = ["Estatísticas por cliente e servidor", "Variância e desvio padrão amostrais (n - 1).",
              "Valores negativos (códigos de falha) são tratados como ausentes.", ""]
    for grupo, arquivo in arquivos:
        dados = pd.read_csv(arquivo)
        ausentes = set(COLUNAS) - set(dados.columns)
        if ausentes:
            raise ValueError(f"Colunas ausentes em {arquivo}: {', '.join(sorted(ausentes))}")
        medicoes = dados.loc[:, COLUNAS].apply(pd.to_numeric, errors="raise")
        # Valores negativos (-1 e -0,001) são códigos de falha da medição, não medidas.
        medicoes = medicoes.mask(medicoes < 0)
        resumo = pd.DataFrame({
            "Média": medicoes.mean(),
            "Mediana": medicoes.median(),
            "Variância": medicoes.var(),
            "Desvio padrão": medicoes.std(),
            "N válidos": medicoes.count(),
        })
        partes.extend((f"{grupo.upper()} — {arquivo.stem} (linhas: {len(dados)})",
                       resumo.to_string(float_format=lambda valor: f"{valor:.8g}", na_rep="N/D"), ""))

    SAIDA.write_text("\n".join(partes) + "\n", encoding="utf-8")
    print(f"Estatísticas de {len(arquivos)} arquivos salvas em {SAIDA}")


if __name__ == "__main__":
    main()
