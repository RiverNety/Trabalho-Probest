# Análise estatística de medições de rede

> 📄 **[Relatório final em PDF](relatorio.pdf)** — métodos, resultados e figuras comentadas.

Trabalho de Estatística e Modelos Probabilísticos sobre medições de desempenho de conexões de Internet. O projeto analisa throughput de download e upload, RTT de download e upload e perda de pacotes para 13 clientes e 7 servidores.

A análise inclui estatísticas descritivas e gráficos, ajuste por máxima verossimilhança (MLE), inferência bayesiana com priors conjugadas e testes de razão de verossimilhança.

A fonte LaTeX do relatório está em `relatorio_latex/`; o [RELATORIO.md](RELATORIO.md) é uma versão resumida em Markdown.

## Organização

- `relatorio.pdf`: relatório final do trabalho.
- `relatorio_latex/`: fonte LaTeX do relatório e tabelas geradas (`tabelas/`).
- `figuras_relatorio/`: figuras extras do relatório (comparação entre grupos, série temporal do cliente 08, preditiva × teste).
- `ndt_tests_corrigido.csv`: conjunto de dados utilizado.
- `clientes/` e `servidores/`: dados separados por cliente e servidor.
- `estatisticas.txt`, `quantis.txt` e `pearson.txt`: tabelas descritivas e correlações.
- `graficos_*.png` e `scatter_*.png`: gráficos exploratórios.
- `resultados_mle/`: estimativas e diagnósticos dos modelos ajustados.
- `resultados_bayes/`: posteriores e comparações preditivas.
- `resultados_item6/`: testes de hipótese e diagnósticos adicionais.
- `projeto_completo.pdf`: enunciado do trabalho.

## Como executar

É necessário ter Python 3 e as bibliotecas NumPy, pandas, SciPy e Matplotlib instaladas:

```bash
python -m pip install numpy pandas scipy matplotlib
```

Na pasta do projeto, execute os scripts nesta ordem:

```bash
python split.py
python estatisticas.py
python quantis.py
python graficos.py
python scatter.py
python pearson.py
python mle.py
python bayes.py
python testes_item6.py
python figuras_relatorio.py
```

Para recompilar o PDF (requer LaTeX com o pacote de hifenização em português):

```bash
cd relatorio_latex
pdflatex relatorio.tex
pdflatex relatorio.tex
```

Depois, copie `relatorio_latex/relatorio.pdf` para a raiz como `relatorio.pdf`.

Os scripts geram ou sobrescrevem seus arquivos de saída. Sete registros têm códigos de falha (−1, ou −0,001 no RTT de download); eles são tratados como ausentes nas estatísticas descritivas e excluídos dos ajustes. A modelagem MLE e bayesiana usa o cliente 08 e o servidor 05; os testes de hipótese comparam os clientes 01 e 08.

Os modelos são aproximações: os gráficos mostram agrupamentos e desvios em relação às distribuições ajustadas. Para a perda de pacotes, o modelo assume 1.000 pacotes por observação, pois as contagens reais não estão disponíveis.
