"""Etapa 3.3: inferência conjugada e avaliação cronológica fora da amostra.

Execute: python bayes.py. Dependências: numpy, pandas e scipy.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from mle import GRUPOS, PACOTES, VARIAVEIS

SAIDA = Path(__file__).resolve().parent / "resultados_bayes"
FRACAO_TREINO = 0.70


def calcular(coluna, modelo, treino, teste):
    """Todas as priors são definidas sem observar o conjunto de teste."""
    if modelo == "normal":
        media = treino.mean()
        variancia = np.mean((treino - media) ** 2)
        if variancia <= 0:
            raise ValueError("Variância de RTT nula no treino.")
        # Prior fraca centrada no zero, com desvio de 1 segundo.
        mu0, tau02 = 0.0, 1.0
        taun2 = 1 / (1 / tau02 + len(treino) / variancia)
        mun = taun2 * (mu0 / tau02 + len(treino) * media / variancia)
        return dict(prior=f"Normal(mu0={mu0} s, variancia={tau02} s²)",
                    posterior=f"Normal(media={mun:.10g} s, variancia={taun2:.10g} s²)",
                    parametro="mu (s)", mle=media, bayes=mun,
                    media_preditiva=mun, variancia_preditiva=variancia + taun2,
                    media_teste=teste.mean(), variancia_teste=np.var(teste, ddof=0),
                    unidade="s", fixo=f"variancia likelihood={variancia:.10g} s²")
    if modelo == "gama":
        # Mbps: evita problemas numéricos e deixa as unidades explícitas.
        treino, teste = treino / 1e6, teste / 1e6
        k, _, escala = stats.gamma.fit(treino, floc=0)
        taxa = 1 / escala
        # Média a0/b0 = taxa MLE do treino; equivalente a uma observação.
        a0, b0 = k, treino.mean()
        an, bn = a0 + len(treino) * k, b0 + treino.sum()
        if an <= 2:
            raise ValueError("Variância preditiva Gama não existe: a_n <= 2.")
        return dict(prior=f"Gamma(forma={a0:.10g}, taxa={b0:.10g} Mbps)",
                    posterior=f"Gamma(forma={an:.10g}, taxa={bn:.10g} Mbps)",
                    parametro="beta (por Mbps)", mle=taxa, bayes=an / bn,
                    media_preditiva=k * bn / (an - 1),
                    variancia_preditiva=k * (k + an - 1) * bn**2 / ((an - 1)**2 * (an - 2)),
                    media_teste=teste.mean(), variancia_teste=np.var(teste, ddof=0),
                    unidade="Mbps", fixo=f"forma k={k:.10g}")
    perdas = np.floor(treino / 100 * PACOTES + 0.5).astype(int)
    perdas_teste = np.floor(teste / 100 * PACOTES + 0.5).astype(int)
    total = len(perdas) * PACOTES
    a0 = b0 = 1.0
    an, bn = a0 + perdas.sum(), b0 + total - perdas.sum()
    p = an / (an + bn)
    # Variância preditiva da fração X/PACOTES, convertida para percentual².
    var_fracao = an * bn * (an + bn + PACOTES) / (PACOTES * (an + bn)**2 * (an + bn + 1))
    return dict(prior="Beta(a0=1, b0=1)", posterior=f"Beta(a={an:.0f}, b={bn:.0f})",
                parametro="p (fração)", mle=perdas.sum() / total, bayes=p,
                media_preditiva=100 * p, variancia_preditiva=10000 * var_fracao,
                media_teste=teste.mean(), variancia_teste=np.var(teste, ddof=0),
                unidade="%", fixo=f"{PACOTES} pacotes por observação; perdas treino={perdas.sum()}",
                media_teste_arredondada=(perdas_teste / PACOTES * 100).mean())


def main():
    SAIDA.mkdir(exist_ok=True)
    resultados = []
    for grupo, caminho in GRUPOS.items():
        tabela = pd.read_csv(caminho)
        datas = pd.to_datetime(tabela["timestamp"], utc=True, errors="coerce")
        if datas.isna().any():
            raise ValueError(f"{grupo}: há datas inválidas; corrija-as antes da divisão.")
        tabela = tabela.assign(_data=datas).sort_values("_data", kind="stable")
        corte = int(len(tabela) * FRACAO_TREINO)
        if corte < 2 or len(tabela) - corte < 2:
            raise ValueError(f"{grupo}: dados insuficientes para treino e teste.")
        treino_df, teste_df = tabela.iloc[:corte], tabela.iloc[corte:]
        for coluna, (_, _, modelo) in VARIAVEIS.items():
            vetores = []
            excluidos = []
            for parte in (treino_df, teste_df):
                valores = pd.to_numeric(parte[coluna], errors="coerce").to_numpy(float)
                valido = np.isfinite(valores)
                if modelo == "gama":
                    valido &= valores > 0
                elif modelo == "binomial":
                    valido &= (valores >= 0) & (valores <= 100)
                else:
                    valido &= valores >= 0
                vetores.append(valores[valido])
                excluidos.append(len(valores) - valido.sum())
            treino, teste = vetores
            if len(treino) < 2 or len(teste) < 2:
                raise ValueError(f"{grupo}/{coluna}: observações válidas insuficientes.")
            resultado = dict(grupo=grupo, variavel=coluna, modelo=modelo,
                             n_treino=len(treino), n_teste=len(teste),
                             excluidos_treino=excluidos[0], excluidos_teste=excluidos[1],
                             inicio_treino=treino_df['_data'].min().isoformat(),
                             fim_treino=treino_df['_data'].max().isoformat(),
                             inicio_teste=teste_df['_data'].min().isoformat(),
                             fim_teste=teste_df['_data'].max().isoformat())
            resultado.update(calcular(coluna, modelo, treino, teste))
            resultados.append(resultado)
    saida = pd.DataFrame(resultados)
    saida.to_csv(SAIDA / "resultados_bayes.csv", index=False, encoding="utf-8-sig")
    colunas = ["grupo", "variavel", "parametro", "mle", "bayes", "media_preditiva",
               "media_teste", "variancia_preditiva", "variancia_teste", "unidade"]
    saida[colunas].to_csv(SAIDA / "comparacao.csv", index=False, encoding="utf-8-sig")
    print(saida[colunas].to_string(index=False))
    print(f"\nResultados em {SAIDA}")


if __name__ == "__main__":
    main()
