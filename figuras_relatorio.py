"""Figuras e tabelas extras usadas no relatório em PDF.

Execute depois de split.py, mle.py, bayes.py e testes_item6.py:
    python figuras_relatorio.py
Gera figuras_relatorio/*.png e as tabelas LaTeX em relatorio_latex/tabelas/.
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from bayes import FRACAO_TREINO
from mle import GRUPOS, PACOTES

BASE = Path(__file__).resolve().parent
FIG = BASE / "figuras_relatorio"
TAB = BASE / "relatorio_latex" / "tabelas"
COLUNAS = ("download_throughput_bps", "rtt_download_sec", "upload_throughput_bps",
           "rtt_upload_sec", "packet_loss_percent")

AZUL, LARANJA, CINZA = "#257de0", "#f47230", "#b5b5b5"
TEXTO, TEXTO2 = "#191919", "#666666"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": TEXTO2,
    "axes.labelcolor": TEXTO, "xtick.color": TEXTO2, "ytick.color": TEXTO2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})


def carregar():
    dados = pd.read_csv(BASE / "ndt_tests_corrigido.csv")
    dados["data"] = pd.to_datetime(dados["timestamp"], utc=True)
    # Valores negativos são códigos de falha da medição: tratados como ausentes.
    dados[list(COLUNAS)] = dados[list(COLUNAS)].mask(dados[list(COLUNAS)] < 0)
    return dados


def dividir(tabela):
    """Mesma divisão cronológica 70/30 usada em bayes.py."""
    tabela = tabela.sort_values("data", kind="stable")
    corte = int(len(tabela) * FRACAO_TREINO)
    return tabela.iloc[:corte], tabela.iloc[corte:]


# ---------------------------------------------------------------- figuras
def fig_comparacao(dados):
    destaque = {"client01", "client08", "server05"}
    fig, eixos = plt.subplots(2, 2, figsize=(11, 8.6), layout="constrained",
                              gridspec_kw={"height_ratios": [13, 7]})
    rng = np.random.default_rng(42)
    for linha, (coluna_grupo, titulo) in enumerate((("client", "Clientes"), ("server", "Servidores"))):
        nomes = sorted(dados[coluna_grupo].unique())
        for col, (var, rotulo, fator) in enumerate((
                ("download_throughput_bps", "Throughput de download (Mbps)", 1e-6),
                ("rtt_download_sec", "RTT de download (ms)", 1e3))):
            ax = eixos[linha, col]
            for i, nome in enumerate(nomes):
                v = dados.loc[dados[coluna_grupo] == nome, var].dropna().to_numpy() * fator
                cor = AZUL if nome in destaque else CINZA
                y = i + rng.uniform(-0.28, 0.28, len(v))
                ax.scatter(v, y, s=5, color=cor, alpha=0.35, linewidths=0)
                ax.plot([np.median(v)] * 2, [i - 0.38, i + 0.38], color=TEXTO, lw=2)
                ax.plot(np.mean(v), i, marker="D", ms=5, color=LARANJA,
                        markeredgecolor="white", markeredgewidth=0.8)
            ax.set_yticks(range(len(nomes)), [n.replace("client", "cliente ").replace("server", "servidor ")
                                              for n in nomes])
            for rotulo_y, nome in zip(ax.get_yticklabels(), nomes):
                if nome in destaque:
                    rotulo_y.set_fontweight("bold")
                    rotulo_y.set_color(TEXTO)
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            ax.set_xlabel(rotulo)
            ax.set_title(titulo, loc="left", fontsize=11, color=TEXTO)
    from matplotlib.lines import Line2D
    legenda = [Line2D([], [], color=TEXTO, lw=2, label="mediana"),
               Line2D([], [], marker="D", ls="", color=LARANJA, label="média"),
               Line2D([], [], marker="o", ls="", color=AZUL, alpha=0.6, label="grupos usados na modelagem e nos testes"),
               Line2D([], [], marker="o", ls="", color=CINZA, label="demais grupos")]
    fig.legend(handles=legenda, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    fig.savefig(FIG / "comparacao_grupos.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_serie_client08(dados):
    c8 = dados[dados["client"] == "client08"]
    treino, teste = dividir(c8)
    corte = treino["data"].max() + (teste["data"].min() - treino["data"].max()) / 2
    mudanca = pd.Timestamp("2025-08-21 15:58", tz="UTC")
    paineis = (("download_throughput_bps", "Download (Mbps)", 1e-6),
               ("upload_throughput_bps", "Upload (Mbps)", 1e-6),
               ("packet_loss_percent", "Perda de pacotes (%)", 1))
    fig, eixos = plt.subplots(3, 1, figsize=(11, 7.6), sharex=True, layout="constrained")
    for ax, (var, rotulo, fator) in zip(eixos, paineis):
        ax.axvspan(corte, c8["data"].max() + pd.Timedelta(hours=6), color="#f2f2f2", zorder=0)
        ax.scatter(treino["data"], treino[var] * fator, s=9, color=AZUL, alpha=0.7, linewidths=0,
                   label="treino (70% mais antigos)")
        ax.scatter(teste["data"], teste[var] * fator, s=9, color=LARANJA, alpha=0.7, linewidths=0,
                   label="teste (30% mais recentes)")
        ax.axvline(corte, color=TEXTO2, ls="--", lw=1.2)
        ax.set_ylabel(rotulo)
    eixos[0].legend(loc="upper left", markerscale=2)
    eixos[0].annotate("mudança de patamar\n(21/08, ~16h UTC)", xy=(mudanca, 600),
                      xytext=(mudanca - pd.Timedelta(days=6.5), 520), color=TEXTO,
                      arrowprops=dict(arrowstyle="->", color=TEXTO2), fontsize=9)
    eixos[-1].xaxis.set_major_locator(mdates.DayLocator(interval=3))
    eixos[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    eixos[-1].set_xlabel("Data da medição (agosto de 2025, UTC)")
    fig.suptitle("Cliente 08 ao longo do tempo e divisão treino/teste", x=0.01, ha="left",
                 fontsize=12, color=TEXTO)
    fig.savefig(FIG / "serie_temporal_client08.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def preditivas(dados):
    """Recalcula as preditivas de bayes.py e confere com resultados_bayes.csv."""
    salvo = pd.read_csv(BASE / "resultados_bayes" / "resultados_bayes.csv")
    saida = {}
    for grupo in GRUPOS:
        coluna = "client" if grupo.startswith("client") else "server"
        treino, teste = dividir(dados[dados[coluna] == grupo])
        for var in ("download_throughput_bps", "rtt_download_sec", "packet_loss_percent"):
            tr, te = treino[var].dropna().to_numpy(), teste[var].dropna().to_numpy()
            if var.startswith("rtt"):
                s2 = np.var(tr)
                taun2 = 1 / (1 / 1.0 + len(tr) / s2)
                mun = taun2 * (len(tr) * tr.mean() / s2)
                dist = stats.norm(mun, np.sqrt(s2 + taun2))
                fator, media = 1e3, mun
            elif var.startswith("download"):
                tr, te = tr / 1e6, te / 1e6
                k, _, _ = stats.gamma.fit(tr, floc=0)
                an, bn = k + len(tr) * k, tr.mean() + tr.sum()
                dist = stats.betaprime(a=k, b=an, scale=bn)
                fator, media = 1, k * bn / (an - 1)
            else:
                x = np.floor(tr / 100 * PACOTES + 0.5)
                an, bn = 1 + x.sum(), 1 + len(x) * PACOTES - x.sum()
                dist = stats.betabinom(PACOTES, an, bn)
                fator, media = 1, 100 * an / (an + bn)
            ref = salvo.query("grupo == @grupo and variavel == @var")["media_preditiva"].item()
            if not np.isclose(media, ref, rtol=1e-6):
                raise RuntimeError(f"Preditiva diverge de bayes.py: {grupo} {var}")
            saida[(grupo, var)] = (dist, te, fator)
    return saida


def fig_preditiva(dados):
    pred = preditivas(dados)
    linhas = (("download_throughput_bps", "Throughput de download (Mbps)"),
              ("rtt_download_sec", "RTT de download (ms)"),
              ("packet_loss_percent", "Perda de pacotes (%)"))
    fig, eixos = plt.subplots(3, 2, figsize=(11, 9.6), layout="constrained")
    for i, (var, rotulo) in enumerate(linhas):
        for j, grupo in enumerate(GRUPOS):
            ax = eixos[i, j]
            dist, te, fator = pred[(grupo, var)]
            valores = te * fator
            if var == "packet_loss_percent":
                ax.hist(valores, bins=np.arange(0, max(valores.max(), 1) + 0.5, 0.5), density=True,
                        color=AZUL, alpha=0.55, label="teste (observado)")
                kk = np.arange(0, PACOTES + 1)
                pmf = dist.pmf(kk) * PACOTES / 100  # massa por ponto percentual
                ax.plot(kk * 100 / PACOTES, pmf, color=LARANJA, lw=2, label="preditiva posterior")
                ax.set_xlim(0, max(valores.max(), dist.ppf(0.9999) * 100 / PACOTES) * 1.05)
            else:
                ax.hist(valores, bins=40, density=True, color=AZUL, alpha=0.55, label="teste (observado)")
                lo = min(valores.min(), dist.ppf(0.0005) * fator)
                hi = max(valores.max(), dist.ppf(0.9995) * fator)
                eixo = np.linspace(max(lo, 0) if var.startswith("download") else lo, hi, 800)
                ax.plot(eixo, dist.pdf(eixo / fator) / fator, color=LARANJA, lw=2, label="preditiva posterior")
            ax.axvline(valores.mean(), color=AZUL, ls="--", lw=1.2)
            ax.axvline(dist.mean() * (fator if var != "packet_loss_percent" else 100 / PACOTES),
                       color=LARANJA, ls="--", lw=1.2)
            ax.set_xlabel(rotulo)
            ax.set_ylabel("Densidade")
            nome = grupo.replace("client", "Cliente ").replace("server", "Servidor ")
            ax.set_title(nome, loc="left", fontsize=10.5, color=TEXTO)
    eixos[0, 0].legend(loc="upper right")
    fig.text(0.5, -0.015, "Linhas tracejadas: média observada no teste (azul) e média preditiva (laranja).",
             ha="center", color=TEXTO2, fontsize=9)
    fig.savefig(FIG / "preditiva_vs_teste.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- tabelas
def br(valor, casas):
    return f"{valor:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def nome_curto(nome):
    return nome.replace("client", "Cliente ").replace("server", "Servidor ")


def tabelas_descritivas(dados):
    blocos = {"throughput": [], "rtt": [], "perda": []}
    for coluna_grupo in ("client", "server"):
        for nome in sorted(dados[coluna_grupo].unique()):
            g = dados[dados[coluna_grupo] == nome]
            d, u = g["download_throughput_bps"].dropna() / 1e6, g["upload_throughput_bps"].dropna() / 1e6
            rd, ru = g["rtt_download_sec"].dropna() * 1e3, g["rtt_upload_sec"].dropna() * 1e3
            p = g["packet_loss_percent"].dropna()
            rotulo = nome_curto(nome)
            if nome in ("client01", "client08", "server05"):
                rotulo = rf"\textbf{{{rotulo}}}"
            blocos["throughput"].append([rotulo, str(len(g)), br(d.mean(), 1), br(d.median(), 1), br(d.std(), 1),
                                         br(d.quantile(.05), 1), br(d.quantile(.10), 1),
                                         br(u.mean(), 1), br(u.median(), 1), br(u.quantile(.05), 1)])
            blocos["rtt"].append([rotulo, br(rd.mean(), 1), br(rd.median(), 1), br(rd.std(), 1),
                                  br(rd.quantile(.90), 1), br(rd.quantile(.95), 1), br(rd.quantile(.99), 1),
                                  br(ru.mean(), 1), br(ru.median(), 1), br(ru.quantile(.99), 1)])
            blocos["perda"].append([rotulo, br(p.mean(), 2), br(p.median(), 2), br(p.std(), 2),
                                    br(p.quantile(.90), 2), br(p.quantile(.95), 2), br(p.quantile(.99), 2),
                                    br(100 * (p == 0).mean(), 1)])
        for chave in blocos:
            blocos[chave].append(None)  # separador clientes/servidores
    for chave, linhas in blocos.items():
        texto = []
        for linha in linhas[:-1]:
            texto.append(r"\midrule" if linha is None else " & ".join(linha) + r" \\")
        (TAB / f"descritiva_{chave}.tex").write_text("\n".join(texto) + "\n", encoding="utf-8")


NOMES_VAR = {
    "rtt_download_sec": "RTT download", "rtt_upload_sec": "RTT upload",
    "download_throughput_bps": "Throughput download", "upload_throughput_bps": "Throughput upload",
    "packet_loss_percent": "Perda",
}


NOMES_CURTOS = {
    "rtt_download_sec": "RTT down", "rtt_upload_sec": "RTT up",
    "download_throughput_bps": "Thr.\\ down", "upload_throughput_bps": "Thr.\\ up",
    "packet_loss_percent": "Perda",
}


def tabela_mle():
    est = pd.read_csv(BASE / "resultados_mle" / "estimativas_mle.csv")
    linhas = []
    for grupo, bloco in est.groupby("grupo", sort=False):
        for _, r in bloco.iterrows():
            nome = NOMES_VAR[r["variavel"]]
            if r["modelo"] == "normal":
                desc = (rf"$\hat\mu={br(r['mu_s'] * 1e3, 2)}$ ms; $\hat\sigma^2={br(r['variancia_s2'] * 1e6, 0)}$ ms$^2$"
                        rf" ($\hat\sigma={br(np.sqrt(r['variancia_s2']) * 1e3, 2)}$ ms)")
                modelo = "Normal"
            elif r["modelo"] == "gama":
                desc = (rf"$\hat k={br(r['forma_k'], 4)}$; $\hat\beta={br(r['taxa_por_Mbps'], 6)}$ Mbps$^{{-1}}$"
                        rf" (média $\hat k/\hat\beta={br(r['forma_k'] / r['taxa_por_Mbps'], 2)}$ Mbps)")
                modelo = "Gama"
            else:
                desc = rf"$\hat p={br(r['p'], 6)}$ ({br(100 * r['p'], 3)}\%), $n_t=1000$"
                modelo = "Binomial"
            linhas.append(f"{nome_curto(grupo)} & {nome} & {modelo} & {int(r['n_valido'])} & {desc} \\\\")
        linhas.append(r"\midrule")
    (TAB / "mle.tex").write_text("\n".join(linhas[:-1]) + "\n", encoding="utf-8")


def tabelas_bayes(dados):
    """Recalcula prior, posterior e preditiva de bayes.py (com conferência) para as tabelas."""
    salvo = pd.read_csv(BASE / "resultados_bayes" / "resultados_bayes.csv")
    post, prev = [], []
    for grupo in GRUPOS:
        coluna = "client" if grupo.startswith("client") else "server"
        treino, teste = dividir(dados[dados[coluna] == grupo])
        for var in NOMES_VAR:
            tr, te = treino[var].dropna().to_numpy(), teste[var].dropna().to_numpy()
            ref = salvo.query("grupo == @grupo and variavel == @var").iloc[0]
            if var.startswith("rtt"):
                s2 = np.var(tr)
                taun2 = 1 / (1 + len(tr) / s2)
                mun = taun2 * (len(tr) * tr.mean() / s2)
                mp, vp, bayes, mle = mun, s2 + taun2, mun, tr.mean()
                prior = r"$\mathcal N(0;\,1\ \mathrm{s}^2)$"
                fixo = rf"$\sigma^2={br(s2 * 1e6, 0)}$ ms$^2$"
                posterior = rf"$\mu_n={br(mun * 1e3, 3)}$ ms; $\tau_n^2={br(taun2 * 1e6, 2)}$ ms$^2$"
                est = (br(mle * 1e3, 3), br(bayes * 1e3, 3), "ms")
                mt, vt = te.mean(), np.var(te)
                linha_prev = (br(mp * 1e3, 2), br(mt * 1e3, 2), br(vp * 1e6, 0), br(vt * 1e6, 0), "ms / ms$^2$")
            elif "throughput" in var:
                tr, te = tr / 1e6, te / 1e6
                k, _, escala = stats.gamma.fit(tr, floc=0)
                a0, b0 = k, tr.mean()
                an, bn = a0 + len(tr) * k, b0 + tr.sum()
                mp = k * bn / (an - 1)
                vp = k * (k + an - 1) * bn ** 2 / ((an - 1) ** 2 * (an - 2))
                bayes, mle = an / bn, 1 / escala
                prior = rf"$\mathrm{{Gama}}({br(a0, 3)};\,{br(b0, 2)})$"
                fixo = rf"$k={br(k, 3)}$"
                posterior = rf"$a_n={br(an, 1)}$; $b_n={br(bn, 1)}$"
                est = (br(mle, 6), br(bayes, 6), "Mbps$^{-1}$")
                mt, vt = te.mean(), np.var(te)
                linha_prev = (br(mp, 2), br(mt, 2), br(vp, 1), br(vt, 1), "Mbps / Mbps$^2$")
            else:
                x = np.floor(tr / 100 * PACOTES + 0.5)
                an, bn = 1 + x.sum(), 1 + len(x) * PACOTES - x.sum()
                p = an / (an + bn)
                vf = an * bn * (an + bn + PACOTES) / (PACOTES * (an + bn) ** 2 * (an + bn + 1))
                mp, vp, bayes, mle = 100 * p, 1e4 * vf, p, x.sum() / (len(x) * PACOTES)
                prior = r"$\mathrm{Beta}(1;\,1)$"
                fixo = rf"$n_t=1000$; $x_{{tot}}={int(x.sum())}$"
                posterior = rf"$a_n={int(an)}$; $b_n={int(bn)}$"
                est = (br(mle, 6), br(bayes, 6), "fração")
                mt, vt = te.mean(), np.var(te)
                linha_prev = (br(mp, 3), br(mt, 3), br(vp, 3), br(vt, 3), r"\% / p.p.$^2$")
            for calc, chave in ((mp, "media_preditiva"), (vp, "variancia_preditiva"), (bayes, "bayes")):
                if not np.isclose(calc, ref[chave], rtol=1e-6):
                    raise RuntimeError(f"Divergência com bayes.py: {grupo} {var} {chave}")
            g = nome_curto(grupo) if var == "rtt_download_sec" else ""  # grupo só na 1ª linha do bloco
            v = NOMES_CURTOS[var]
            post.append(f"{g} & {v} & {fixo} & {prior} & {posterior} & {est[0]} & {est[1]} \\\\")
            prev.append(f"{g} & {v} & " + " & ".join(linha_prev) + r" \\")
        post.append(r"\midrule")
        prev.append(r"\midrule")
    (TAB / "bayes_posterior.tex").write_text("\n".join(post[:-1]) + "\n", encoding="utf-8")
    (TAB / "bayes_preditiva.tex").write_text("\n".join(prev[:-1]) + "\n", encoding="utf-8")


def tabela_lrt():
    t = pd.read_csv(BASE / "resultados_item6" / "testes_lrt.csv")
    g, n = t.iloc[0], t.iloc[1]
    linhas = [
        rf"$n_A$; $n_B$ & {int(g['n_a'])}; {int(g['n_b'])} & {int(n['n_a'])}; {int(n['n_b'])} \\",
        rf"$\bar Y_A$; $\bar Y_B$ & {br(g['media_a'], 3)}; {br(g['media_b'], 3)} Mbps & "
        rf"{br(n['media_a'] * 1e3, 3)}; {br(n['media_b'] * 1e3, 3)} ms \\",
        rf"Média conjunta $\bar Y$ & {br(g['media_conjunta'], 3)} Mbps & {br(n['media_conjunta'] * 1e3, 3)} ms \\",
        rf"Parâmetro comum (MLE) & $\hat k={br(g['estimativa_comum'], 6)}$ & "
        rf"$\hat\sigma^2={br(n['estimativa_comum'] * 1e6, 1)}$ ms$^2$ \\",
        rf"$\hat\beta$ ($H_0$; $A$; $B$) [Mbps$^{{-1}}$] & {br(g['parametro_h0'], 6)}; {br(g['parametro_a'], 6)}; "
        rf"{br(g['parametro_b'], 6)} & --- \\",
        rf"$\ell_0$; $\ell_1$ & {br(g['log_verossimilhanca_h0'], 2)}; {br(g['log_verossimilhanca_h1'], 2)} & "
        rf"{br(n['log_verossimilhanca_h0'], 2)}; {br(n['log_verossimilhanca_h1'], 2)} \\",
        rf"$W_{{obs}}$ (fórmula fechada) & {br(g['w'], 3)} & {br(n['w'], 3)} \\",
        rf"$2(\ell_1-\ell_0)$ (conferência) & {br(g['verificacao_2_delta_logl'], 3)} & {br(n['verificacao_2_delta_logl'], 3)} \\",
        rf"$\chi^2_{{1;\,0,95}}$ & {br(g['valor_critico'], 4)} & {br(n['valor_critico'], 4)} \\",
        rf"Valor-p & ${br(g['valor_p'] / 10 ** np.floor(np.log10(g['valor_p'])), 2)}\times10^{{{int(np.floor(np.log10(g['valor_p'])))}}}$"
        rf" & {br(n['valor_p'], 4)} \\",
        rf"Decisão ($\alpha=0{{,}}05$) & {g['decisao'].replace('H0', '$H_0$')} & {n['decisao'].replace('H0', '$H_0$')} \\",
    ]
    texto = re.sub(r"(?<=[ ;])-(?=\d)", "$-$", "\n".join(linhas))  # sinal de menos tipográfico
    (TAB / "lrt.tex").write_text(texto + "\n", encoding="utf-8")


def main():
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    dados = carregar()
    fig_comparacao(dados)
    fig_serie_client08(dados)
    fig_preditiva(dados)
    tabelas_descritivas(dados)
    tabela_mle()
    tabelas_bayes(dados)
    tabela_lrt()
    print(f"Figuras em {FIG} e tabelas em {TAB}")


if __name__ == "__main__":
    main()
