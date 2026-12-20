"""Item 6: testes LRT para throughput e RTT de download dos clientes 01 e 08.

Execute: python testes_item6.py. Requer numpy, pandas e scipy.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import gammaln
from mle import ajustar, desenhar

BASE = Path(__file__).resolve().parent
GRUPOS = ("client01", "client08")
ALPHA = 0.05


def carregar(grupo, coluna, positivo=False):
    tabela = pd.read_csv(BASE / "clientes" / f"{grupo}.csv")
    x = pd.to_numeric(tabela[coluna], errors="coerce").to_numpy(float)
    mascara = np.isfinite(x) & ((x > 0) if positivo else (x >= 0))
    if mascara.sum() < 2:
        raise ValueError(f"Dados insuficientes: {grupo}, {coluna}")
    return x[mascara], int((~mascara).sum())


def gamma_loglik(x, k, beta):
    return len(x) * (k * np.log(beta) - gammaln(k)) + (k - 1) * np.log(x).sum() - beta * x.sum()


def teste_gama(a, b):
    # Estima uma forma comum por MLE sob H1, permitindo uma taxa por grupo.
    def objetivo(log_k):
        k = np.exp(log_k)
        return -(gamma_loglik(a, k, k / a.mean()) + gamma_loglik(b, k, k / b.mean()))
    ajuste = optimize.minimize_scalar(objetivo, bounds=(-12, 15), method="bounded")
    if not ajuste.success:
        raise RuntimeError("Não foi possível estimar a forma comum da Gama.")
    k = np.exp(ajuste.x)
    media = (a.sum() + b.sum()) / (len(a) + len(b))
    beta0, betaa, betab = k / media, k / a.mean(), k / b.mean()
    ll0 = gamma_loglik(a, k, beta0) + gamma_loglik(b, k, beta0)
    ll1 = gamma_loglik(a, k, betaa) + gamma_loglik(b, k, betab)
    w = 2 * k * (len(a) * np.log(media / a.mean()) + len(b) * np.log(media / b.mean()))
    return dict(parametro_comum="forma k", estimativa_comum=k, media_conjunta=media,
                parametro_h0=beta0, parametro_a=betaa, parametro_b=betab,
                log_verossimilhanca_h0=ll0, log_verossimilhanca_h1=ll1,
                w=w, verificacao_2_delta_logl=2 * (ll1 - ll0), unidade="Mbps")


def teste_normal(a, b):
    media = (a.sum() + b.sum()) / (len(a) + len(b))
    # MLE da variância comum sob H1, com médias separadas e divisor nA+nB.
    var = (((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()) / (len(a) + len(b))
    if var <= 0:
        raise ValueError("Variância comum nula.")
    ll0 = stats.norm.logpdf(a, media, np.sqrt(var)).sum() + stats.norm.logpdf(b, media, np.sqrt(var)).sum()
    ll1 = stats.norm.logpdf(a, a.mean(), np.sqrt(var)).sum() + stats.norm.logpdf(b, b.mean(), np.sqrt(var)).sum()
    w = len(a) * len(b) / (len(a) + len(b)) * (a.mean() - b.mean())**2 / var
    return dict(parametro_comum="variancia comum (s²)", estimativa_comum=var,
                media_conjunta=media, parametro_h0=media, parametro_a=a.mean(),
                parametro_b=b.mean(), log_verossimilhanca_h0=ll0,
                log_verossimilhanca_h1=ll1, w=w,
                verificacao_2_delta_logl=2 * (ll1 - ll0), unidade="s")


def main():
    resultados = []
    for coluna, teste, positivo, fator in [
        ("download_throughput_bps", teste_gama, True, 1e-6),
        ("rtt_download_sec", teste_normal, False, 1.0),
    ]:
        a, excluidos_a = carregar(GRUPOS[0], coluna, positivo)
        b, excluidos_b = carregar(GRUPOS[1], coluna, positivo)
        a, b = a * fator, b * fator
        resultado = dict(variavel=coluna, grupo_a=GRUPOS[0], grupo_b=GRUPOS[1],
                         n_a=len(a), n_b=len(b), excluidos_a=excluidos_a,
                         excluidos_b=excluidos_b, media_a=a.mean(), media_b=b.mean(),
                         variancia_a=np.var(a), variancia_b=np.var(b))
        resultado.update(teste(a, b))
        resultado.update(alpha=ALPHA, valor_critico=stats.chi2.ppf(1 - ALPHA, 1),
                         valor_p=stats.chi2.sf(resultado["w"], 1),
                         decisao="Rejeitar H0" if resultado["w"] > stats.chi2.ppf(1 - ALPHA, 1) else "Não rejeitar H0")
        resultados.append(resultado)
    saida = BASE / "resultados_item6"
    saida.mkdir(exist_ok=True)
    tabela = pd.DataFrame(resultados)
    tabela.to_csv(saida / "testes_lrt.csv", index=False, encoding="utf-8-sig")
    # Diagnósticos individuais complementam a avaliação das hipóteses do teste.
    for grupo in GRUPOS:
        dados_grupo = pd.read_csv(BASE / "clientes" / f"{grupo}.csv")
        for coluna, titulo, unidade, modelo in (
            ("download_throughput_bps", "Throughput download", "Mbps", "gama"),
            ("rtt_download_sec", "RTT download", "s", "normal"),
        ):
            dados, dist, _, _ = ajustar(dados_grupo[coluna], modelo)
            desenhar(dados, dist, modelo, f"{grupo} — {titulo}", unidade,
                     saida / f"diagnostico_{grupo}_{coluna}.png")
    print(tabela.T.to_string())
    print(f"\nResultados: {saida / 'testes_lrt.csv'}")


if __name__ == "__main__":
    main()
