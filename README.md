# Análise estatística de medições de rede

Trabalho de Estatística e Modelos Probabilísticos sobre medições de desempenho de conexões de Internet. O projeto analisa throughput de download e upload, RTT de download e upload e perda de pacotes para 13 clientes e 7 servidores.

A análise inclui estatísticas descritivas e gráficos, ajuste por máxima verossimilhança (MLE), inferência bayesiana com priors conjugadas e testes de razão de verossimilhança. O [relatório](RELATORIO.md) apresenta os métodos, resultados e limitações.

## Organização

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
```

Os scripts geram ou sobrescrevem seus arquivos de saída. A modelagem MLE e bayesiana usa o cliente 08 e o servidor 05; os testes de hipótese comparam os clientes 01 e 08.

Os modelos são aproximações: os gráficos mostram agrupamentos e desvios em relação às distribuições ajustadas. Para a perda de pacotes, o modelo assume 1.000 pacotes por observação, pois as contagens reais não estão disponíveis.
