"""Calcula quantis das medições separadas por cliente e servidor."""

from pathlib import Path

import pandas as pd


BASE = Path(__file__).resolve().parent
SAIDA = BASE / "quantis.txt"
COLUNAS = (
    "download_throughput_bps",
    "rtt_download_sec",
    "upload_throughput_bps",
    "rtt_upload_sec",
    "packet_loss_percent",
)
QUANTIS = (0.05, 0.10, 0.50, 0.90, 0.95, 0.99)


def main():
    arquivos = [(grupo, arquivo) for grupo in ("clientes", "servidores")
                for arquivo in sorted((BASE / grupo).glob("*.csv"))]
    if not arquivos:
        raise FileNotFoundError("Nenhum CSV encontrado nas pastas clientes e servidores. Execute split.py primeiro.")

    partes = ["Quantis por cliente e servidor", "Quantis: 5%, 10%, 50%, 90%, 95% e 99%.",
              "Valores negativos (códigos de falha) são tratados como ausentes.", ""]
    for grupo, arquivo in arquivos:
        dados = pd.read_csv(arquivo)
        ausentes = set(COLUNAS) - set(dados.columns)
        if ausentes:
            raise ValueError(f"Colunas ausentes em {arquivo}: {', '.join(sorted(ausentes))}")
        medicoes = dados.loc[:, COLUNAS].apply(pd.to_numeric, errors="raise")
        # Valores negativos (-1 e -0,001) são códigos de falha da medição, não medidas.
        medicoes = medicoes.mask(medicoes < 0)
        resumo = medicoes.quantile(QUANTIS).T
        resumo.columns = [f"{q:.0%}" for q in QUANTIS]
        resumo["N válidos"] = medicoes.count()
        partes.extend((f"{grupo.upper()} — {arquivo.stem} (linhas: {len(dados)})",
                       resumo.to_string(float_format=lambda valor: f"{valor:.8g}", na_rep="N/D"), ""))

    SAIDA.write_text("\n".join(partes) + "\n", encoding="utf-8")
    print(f"Quantis de {len(arquivos)} arquivos salvos em {SAIDA}")


if __name__ == "__main__":
    main()
