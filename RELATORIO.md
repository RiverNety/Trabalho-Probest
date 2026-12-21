# Análise estatística de medições de rede

> Versão resumida. O relatório completo, com as figuras comentadas, está em [relatorio.pdf](relatorio.pdf).

## 1. Introdução e dados

O objetivo é descrever medições de desempenho de rede, ajustar distribuições por máxima verossimilhança, realizar inferência bayesiana e comparar dois clientes por testes de razão de verossimilhança. O conjunto contém 7.087 registros, 13 clientes e 7 servidores, de 1 a 30 de agosto de 2025 (horários UTC). As variáveis são throughput e RTT de download e upload, além do percentual de perda de pacotes. Não há células vazias, mas 7 registros têm códigos de falha (−1, ou −0,001 no RTT de download), tratados como ausentes nas estatísticas descritivas; nenhum deles pertence aos grupos modelados. O throughput é originalmente expresso em bits/s, o RTT em segundos e a perda em percentual.

Os scripts [estatisticas.py](estatisticas.py) e [quantis.py](quantis.py) calculam as tabelas completas para cada cliente e servidor: [estatísticas](estatisticas.txt) e [quantis](quantis.txt). A variância nessas tabelas usa divisor n−1; as variâncias MLE abaixo usam divisor n. Os quantis 90%, 95% e 99% permitem observar episódios de RTT elevado e seus extremos; os quantis 5% e 10% de throughput ajudam a caracterizar desempenho baixo. A mediana complementa a média em distribuições assimétricas ou com grupos distintos.

## 2. Análise exploratória

O cliente 08 e o servidor 05 foram escolhidos para a modelagem por apresentarem desempenho interessante: o cliente 08 tem throughput de download médio de 233,89 Mbps e perda média de 5,06%, enquanto o servidor 05 apresenta RTT de download médio de 123,08 ms e throughput de download médio de 201,20 Mbps. Como comparação, o cliente 01 apresenta 650,33 Mbps e perda média de 0,52%; o servidor 01 apresenta RTT de download médio de 11,29 ms e throughput de 642,23 Mbps. As diferenças entre servidores podem refletir diferenças de composição dos clientes e condições de medição; não demonstram causa.

Os histogramas e boxplots das cinco variáveis estão em [cliente 08](graficos_client08.png) e [servidor 05](graficos_server05.png); os gráficos de dispersão estão em [cliente 08](scatter_client08.png) e [servidor 05](scatter_server05.png). As medições formam agrupamentos e, em vários casos, apresentam assimetria e valores afastados. Os gráficos de dispersão indicam agrupamentos relacionados às categorias de cliente ou servidor, o que sugere heterogeneidade; essas relações são observacionais e não estabelecem causalidade.

### Agrupamentos inesperados nos gráficos

Inicialmente, esperávamos que os pontos dos gráficos de dispersão estivessem distribuídos de maneira mais uniforme nas faixas observadas. Em vez disso, aparecem regiões densas, faixas quase horizontais ou verticais e intervalos com poucas medições. Essa expectativa foi visual e exploratória: não foi ajustada nem testada uma distribuição uniforme como hipótese estatística. Uma concentração de pontos, isoladamente, também não demonstra que os modelos Normal ou Gama sejam inadequados, pois eles próprios preveem concentrações; a comparação com as curvas ajustadas e os gráficos QQ ajuda a avaliar o ajuste.

No cliente 08, o gráfico de RTT versus throughput de download mostra, entre outros grupos, medições com RTT baixo e download próximo de 100 Mbps, outras com RTT baixo e download próximo de 900 Mbps e concentrações com RTT ao redor de 120 ms e throughput mais baixo. No servidor 05, há grupos de RTT próximos de 10, 120 e 220 ms; no gráfico de throughput de download versus upload, também se observam faixas com valores semelhantes e alguns agrupamentos associados a determinadas cores de clientes. As faixas são aproximações visuais, não limites obtidos por um algoritmo de agrupamento, e as categorias podem se sobrepor.

Como possibilidades a investigar, esses padrões podem refletir diferenças entre servidores ou clientes, capacidades das conexões, rotas ou períodos de medição. As cores mostram a composição dos pontos por servidor ou cliente, mas não identificam, por si só, qual fator produziu cada agrupamento. Não há informação suficiente nesta análise para afirmar uma causa ou uma relação causal. Uma investigação posterior poderia comparar os grupos por servidor, cliente e horário e verificar se continuam presentes dentro de cada categoria.

Os coeficientes em [pearson.txt](pearson.txt) resumem associações lineares globais, mas podem ser influenciados pela mistura de grupos e não descrevem necessariamente as relações dentro de cada um. Por exemplo, para RTT e download, a correlação é −0,317 no cliente 08 e −0,770 no servidor 05; para perda e download no servidor 05, é −0,008, próxima de zero. Assim, não é correto afirmar que todos os pares apresentaram uma relação linear relevante, e correlação não demonstra causalidade.

Como modelos candidatos, adotam-se Normal para os RTTs, Gama para os throughputs positivos e Binomial para as perdas. A Normal é conveniente para o modelo conjugado solicitado, embora possa atribuir probabilidade a RTTs negativos e não representar multimodalidade. A Gama tem suporte positivo, mas não necessariamente representa agrupamentos. Para a Binomial, supõe-se uma probabilidade de perda comum e 1.000 pacotes por medição; essas são hipóteses e devem ser confrontadas com os diagnósticos.

## 3. Máxima verossimilhança

Para uma amostra de RTT r, sob Normal com média e variância desconhecidas, os estimadores são

\[
\hat\mu=\bar r,\qquad \hat\sigma^2=n^{-1}\sum_i(r_i-\bar r)^2.
\]

Para as perdas, a contagem aproximada é \(x_t=\lfloor1000 f_t/100+0,5\rfloor\), com \(f_t\) em percentual. Então \(\hat p=\sum_t x_t/(1000n)\). O arredondamento e o número fixo de pacotes são aproximações, não dados observados.

Para throughput \(y_i>0\), com Gama de forma \(k\) e taxa \(\beta\), a log-verossimilhança é

\[
\ell=n(k\log\beta-\log\Gamma(k))+(k-1)\sum_i\log y_i-\beta\sum_i y_i.
\]

O estimador satisfaz \(\hat\beta=\hat k/\bar y\), sendo \(\hat k\) a solução numérica de \(\log \hat k-\psi(\hat k)=\log\bar y-n^{-1}\sum_i\log y_i\). A tabela completa está em [estimativas MLE](resultados_mle/tabela_estimativas_mle.csv); a taxa abaixo usa Mbps como unidade da observação.

| Grupo | Variável | Estimativas |
|---|---|---|
| Cliente 08 | RTT download | μ = 0,054419 s; σ² = 0,004531 s² |
| Cliente 08 | RTT upload | μ = 0,040777 s; σ² = 0,003855 s² |
| Cliente 08 | Throughput download | k = 1,13847; β = 0,004868 por Mbps |
| Cliente 08 | Throughput upload | k = 1,29935; β = 0,005752 por Mbps |
| Cliente 08 | Perda | p = 0,050574 |
| Servidor 05 | RTT download | μ = 0,123079 s; σ² = 0,004566 s² |
| Servidor 05 | RTT upload | μ = 0,124031 s; σ² = 0,004730 s² |
| Servidor 05 | Throughput download | k = 1,79050; β = 0,008899 por Mbps |
| Servidor 05 | Throughput upload | k = 2,23720; β = 0,014135 por Mbps |
| Servidor 05 | Perda | p = 0,027466 |

Os histogramas com densidade ou massa e os QQ plots das dez combinações são gerados em [resultados_mle](resultados_mle/). Em particular, os diagnósticos de perda do [cliente 08](resultados_mle/client08_packet_loss_percent.png) e do [servidor 05](resultados_mle/server05_packet_loss_percent.png) mostram muitos valores próximos de zero e uma cauda muito mais ampla do que a Binomial ajustada; os QQ plots afastam-se fortemente da diagonal. A hipótese de uma única probabilidade de perda constante é questionável. As distribuições dos RTTs e throughputs também apresentam agrupamentos que as distribuições simples podem não reproduzir; os diagnósticos devem ser apresentados ao lado dos valores numéricos. A escolha de um modelo conjugado facilita os cálculos, mas não garante bom ajuste.

Em particular, os RTTs de download do cliente 08 e do servidor 05 têm concentrações em faixas separadas e QQ plots em degraus; a Normal ajustada também inclui valores negativos. O throughput de download do cliente 08 apresenta concentrações próximas de 100 e 900 Mbps, enquanto o servidor 05 apresenta vários grupos, incluindo um próximo de 600 Mbps. Em ambos, a curva Gama suaviza essas concentrações e o QQ plot se afasta da diagonal. Esses exemplos mostram que os ajustes devem ser tratados como aproximações limitadas.

## 4. Inferência bayesiana e previsão

Para cada grupo, os dados foram ordenados cronologicamente: os primeiros 70% formam o treino e os últimos 30% o teste. Os valores fixos \(\sigma^2\) e \(k\) foram reestimados somente no treino para evitar usar dados de teste no ajuste, diferindo das estimativas da seção anterior feitas com toda a amostra. As datas, os parâmetros numéricos das priors e posteriores e as contagens estão em [resultados bayesianos completos](resultados_bayes/resultados_bayes.csv). A tabela [comparação](resultados_bayes/comparacao.csv) contém todas as médias e variâncias previstas e observadas e os MLEs calculados no mesmo treino.

### 4.1 RTT: Normal–Normal

Usa-se \(r_i|\mu\sim N(\mu,\sigma^2)\), com \(\sigma^2\) fixada pelo MLE do treino, e prior \(\mu\sim N(0,1\,s^2)\). A prior é ampla na escala dos RTTs, embora permita médias negativas. A posterior é \(N(\mu_n,\tau_n^2)\), onde

\[
\tau_n^2=(1/\tau_0^2+n/\sigma^2)^{-1},\quad
\mu_n=\tau_n^2(\mu_0/\tau_0^2+n\bar r/\sigma^2).
\]

A preditiva para um novo RTT é \(N(\mu_n,\sigma^2+\tau_n^2)\). Assim, sua média é \(\mu_n\) e sua variância é \(\sigma^2+\tau_n^2\).

### 4.2 Perda: Beta–Binomial

Com \(X_t|p\sim Binomial(1000,p)\), adota-se prior uniforme \(p\sim Beta(1,1)\). Se \(x\) é a soma das perdas aproximadas no treino e \(N=1000n\), a posterior é \(Beta(a,b)\), com \(a=1+x\), \(b=1+N-x\). Para um novo período, \(X_*\) tem distribuição beta-binomial:

\[
P(X_*=j)=\binom{1000}{j}\frac{B(a+j,b+1000-j)}{B(a,b)}.
\]

A média da fração prevista é \(a/(a+b)\), e sua variância é \(ab(a+b+1000)/[1000(a+b)^2(a+b+1)]\). Multiplicam-se esses valores por 100 e 10.000, respectivamente, para obter média em percentual e variância em pontos percentuais ao quadrado. O uso de 1.000 pacotes e a independência assumida podem produzir uma posterior excessivamente concentrada; as contagens não foram medidas.

### 4.3 Throughput: Gama–Gama

Com \(Y_i|\beta\sim Gamma(k,\beta)\), em parametrização forma–taxa, fixa-se \(k\) no MLE do treino. Escolheu-se \(\beta\sim Gamma(a_0,b_0)\) com \(a_0=k\) e \(b_0=\bar y\), usando Mbps. Essa prior de Bayes empírico depende do treino, tem média \(k/\bar y\) e peso equivalente a uma observação. A posterior é \(Gamma(a,b)\), com \(a=a_0+nk\) e \(b=b_0+\sum_i y_i\).

A preditiva tem densidade, para \(y>0\),

\[
f(y|D)=\frac{\Gamma(k+a)}{\Gamma(k)\Gamma(a)}\frac{1}{b}
\left(\frac yb\right)^{k-1}\left(1+\frac yb\right)^{-(k+a)}.
\]

Ela equivale a \(bZ\), com \(Z\sim BetaPrime(k,a)\). Sua média é \(kb/(a-1)\), para \(a>1\), e sua variância é \(k(k+a-1)b^2/[(a-1)^2(a-2)]\), para \(a>2\).

### 4.4 Comparações e discussão

No cliente 08, o throughput de download previsto tem média 89,73 Mbps e variância 154,92 Mbps²; no teste, a média foi 569,00 Mbps e a variância 122.780,07 Mbps². Para upload, a média prevista foi 91,75 Mbps e a observada 537,75 Mbps. Isso sugere mudança relevante entre períodos, que o modelo estacionário não captura. A perda média prevista foi 6,99%, contra 0,57% no teste; a variância preditiva foi 0,652 contra 3,208 pontos percentuais² observados. No servidor 05, o throughput médio de download previsto foi 203,42 Mbps contra 196,83 Mbps observados, mas a concordância de médias não garante bom ajuste de toda a distribuição.

Na comparação com MLE usando o treino, as médias posteriores da Normal e da Beta ficaram próximas dos MLEs. A média posterior da taxa Gama coincide com o MLE por construção da prior empírica; isso não é evidência independente de concordância. A posterior e a preditiva dependem das hipóteses de distribuição e independência, além da escolha dos hiperparâmetros.

## 5. Testes de razão de verossimilhança

Comparam-se cliente 01 (A, n=476) e cliente 08 (B, n=625), escolhidos pela diferença exploratória de throughput; usam-se as medições de download. O nível de significância é 5%, com referência \(\chi^2_1\) e valor crítico 3,84146. Os detalhes numéricos estão em [testes LRT](resultados_item6/testes_lrt.csv).

### 5.1 Throughput Gama

Com forma comum fixa \(k\), \(H_0:\beta_A=\beta_B=\beta\) e \(H_1:\beta_A\ne\beta_B\). Sob cada hipótese, a verossimilhança é o produto das densidades \(\beta_g^k y_{gi}^{k-1}e^{-\beta_g y_{gi}}/\Gamma(k)\), com taxa comum em \(H_0\) e taxas separadas em \(H_1\). Para \(k\) fixo, os máximos ocorrem em \(\hat\beta=k/\bar Y\), \(\hat\beta_A=k/\bar Y_A\), \(\hat\beta_B=k/\bar Y_B\). Ao substituir na diferença das log-verossimilhanças, os termos com \(\Gamma(k)\), \(\sum\log y\) e os termos lineares se cancelam, resultando em

\[
W=2k\left[n_A\log(\bar Y/\bar Y_A)+n_B\log(\bar Y/\bar Y_B)\right].
\]

A forma comum foi estimada por perfil sob \(H_1\): \(\hat k=1,406816\). As médias são 650,329 e 233,890 Mbps; a conjunta é 413,931 Mbps. Obteve-se \(W=398,786\) e p ≈ \(1,01\times10^{-88}\); rejeita-se \(H_0\) na referência adotada.

### 5.2 RTT Normal

Com variância comum fixa, \(H_0:\mu_A=\mu_B=\mu\) e \(H_1:\mu_A\ne\mu_B\). Em ambas as hipóteses, a verossimilhança é o produto das densidades Normais, com média comum em \(H_0\) e uma média por grupo em \(H_1\). Os MLEs das médias são \(\bar Y\) sob \(H_0\) e \(\bar Y_A,\bar Y_B\) sob \(H_1\). Como

\[
SSE_0-SSE_1=\frac{n_A n_B}{n_A+n_B}(\bar Y_A-\bar Y_B)^2,
\]

a razão de verossimilhança com variância fixa fornece

\[
W=\frac{1}{\sigma^2}\frac{n_A n_B}{n_A+n_B}(\bar Y_A-\bar Y_B)^2.
\]

As médias foram 44,897 e 54,419 ms. A variância comum foi estimada por MLE sob \(H_1\), com divisor \(n_A+n_B\): 0,003818 s². O resultado foi \(W=6,418\), p=0,0113; rejeita-se \(H_0\) na referência adotada.

### 5.3 Limitações dos testes

As fórmulas tratam \(k\) e \(\sigma^2\) como fixos, mas seus valores foram estimados nos mesmos dados; a referência qui-quadrado é aproximada. Os [diagnósticos do RTT do cliente 01](resultados_item6/diagnostico_client01_rtt_download_sec.png) e do [throughput do cliente 01](resultados_item6/diagnostico_client01_download_throughput_bps.png) mostram agrupamentos e fortes desvios dos modelos; existem diagnósticos equivalentes para o cliente 08 na mesma pasta. A hipótese de forma Gama comum e a de variância Normal comum não estão garantidas. Medições próximas no tempo e uso de servidores diferentes também podem gerar dependência ou confusão. Portanto, as rejeições são condicionais às hipóteses e não estabelecem causalidade. Outros modelos e métodos que considerem tempo e agrupamentos seriam úteis em análise posterior.

## 6. Conclusão e uso de ferramentas

As análises revelam diferenças de desempenho entre grupos e variação relevante entre períodos. Os modelos conjugados permitem obter estimativas e previsões, mas os gráficos mostram que algumas distribuições simples não descrevem adequadamente os dados. As inferências e conclusões devem ser lidas com essas limitações.

O ChatGPT/Codex foi utilizado para auxiliar na implementação dos scripts, geração dos gráficos, cálculos e redação. Os resultados devem ser revisados pelos autores. Código utilizado: [repositório local](.) — acrescentar aqui o endereço público ou compartilhado do repositório, caso seja exigido na entrega.
