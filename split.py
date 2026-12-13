"""Separa o arquivo de testes em CSVs por cliente e por servidor."""

import csv
from contextlib import ExitStack
from pathlib import Path


BASE = Path(__file__).resolve().parent
ENTRADA = BASE / "ndt_tests_corrigido.csv"


def main():
    with ENTRADA.open(encoding="utf-8-sig", newline="") as arquivo, ExitStack() as pilha:
        leitor = csv.DictReader(arquivo)
        colunas = leitor.fieldnames
        obrigatorias = {"client", "server"}
        if not colunas or not obrigatorias.issubset(colunas):
            raise ValueError("O CSV não contém todas as colunas necessárias.")

        escritores = {}
        for linha in leitor:
            for coluna, pasta in (("client", "clientes"), ("server", "servidores")):
                valor = linha[coluna]
                if not valor or Path(valor).name != valor or valor in {".", ".."}:
                    raise ValueError(f"Valor inválido na coluna {coluna}: {valor!r}")
                chave = (coluna, valor)
                if chave not in escritores:
                    destino = BASE / pasta
                    destino.mkdir(exist_ok=True)
                    saida = pilha.enter_context(
                        (destino / f"{valor}.csv").open("w", encoding="utf-8", newline="")
                    )
                    escritor = csv.DictWriter(saida, fieldnames=colunas)
                    escritor.writeheader()
                    escritores[chave] = escritor
                escritores[chave].writerow(linha)

    clientes = sum(coluna == "client" for coluna, _ in escritores)
    servidores = sum(coluna == "server" for coluna, _ in escritores)
    print(f"Criados {clientes} CSVs de clientes e {servidores} CSVs de servidores.")


if __name__ == "__main__":
    main()
