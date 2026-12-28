# Previsão de demanda para reposição de estoque

[![CI](https://github.com/GabrielUlhoa/previsao-demanda/actions/workflows/ci.yml/badge.svg)](https://github.com/GabrielUlhoa/previsao-demanda/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-2F4C8A)
![LightGBM](https://img.shields.io/badge/modelo-LightGBM-8E1E17)
![Streamlit](https://img.shields.io/badge/app-Streamlit-C09553)

Prevê as próximas 4 semanas de vendas dos 50 produtos mais vendidos de um varejista online e sugere quanto comprar. O projeto também testa, sem maquiagem, se um modelo de machine learning compensa em relação a uma média móvel.

![Tela completa do app: sugestão de compra, histórico, previsão e erro do produto](reports/figuras/app.png)

| | |
|---|---|
| **Pergunta** | Quanto comprar de cada produto para atravessar as próximas semanas? |
| **Dados** | Online Retail II (UCI): cerca de 1 milhão de linhas de venda, de 2009 a 2011 |
| **Resultado** | WAPE de 51,2% no teste, contra 54,1% da média móvel. Ganho pequeno e ainda não conclusivo |
| **Ferramentas** | Python, pandas, statsmodels, LightGBM, MLflow, Streamlit, pytest |

**Conteúdo:** [Problema](#o-problema) · [App](#o-app-em-uso) · [Resultado](#resultado) · [Como rodar](#como-rodar) · [Dados](#dados-e-regras-de-limpeza) · [Avaliação](#como-a-avaliação-evita-se-enganar) · [Decisões](#decisões-técnicas) · [Estoque](#sugestão-de-estoque) · [Limitações](#limitações)

## O problema

Comprar de menos gera falta; comprar demais prende dinheiro em estoque. Para decidir a compra é preciso saber quanto deve vender até a próxima entrega **e** o tamanho provável do erro dessa previsão. O segundo número define o estoque de segurança.

## O app em uso

**1. Ajuste as premissas e veja a compra mudar.** Neste exemplo há 1.200 unidades em estoque e 300 já pedidas, com nível de serviço de 95% e lotes de 100. O estoque-alvo é 6.353; descontadas as 1.500 unidades, faltam 4.853, que viram 4.900 no lote.

![App com estoque atual, pedido em aberto, nível de serviço e lote preenchidos](reports/figuras/app_premissas.png)

**2. Compare com o que o modelo teria previsto no passado.** A linha pontilhada mostra previsões feitas sem conhecer aquelas semanas. Ela acompanha o nível das vendas, mas não antecipa os picos.

![Vendas reais e previsões feitas na época para o mesmo produto](reports/figuras/app_avaliacao.png)

**3. Veja quanto confiar em cada produto.** O fim da página traz as próximas 4 semanas com mínimo e máximo, e o erro medido para o produto escolhido.

## Resultado

**O LightGBM errou menos que a média móvel, mas o ganho é pequeno e não está garantido.** No teste final o WAPE caiu de 54,1% para 51,2% (−2,9 pontos). O intervalo de 95% dessa diferença vai de −5,9 a +0,3 ponto: como inclui o zero, o teste sozinho não comprova a vantagem. Na validação, com mais janelas, o ganho foi de 4,3 pontos, com intervalo de −7,0 a −2,3; esse número tende a ser otimista, porque as mesmas janelas serviram para escolher o modelo.

![WAPE por modelo na validação e no teste](reports/figuras/wape_por_modelo.png)

Teste final: 12 semanas (12/09 a 04/12/2011), 3 janelas, 50 produtos por janela.

| Modelo | WAPE | MAE (un./semana) | Viés | Cobertura do intervalo de 80% |
|---|---:|---:|---:|---:|
| LightGBM (mediana, L1) | 51,1% | 238,3 | −23,1% | 76,8% |
| **LightGBM (média, Tweedie), usado no app** | **51,2%** | **238,6** | **−5,7%** | **78,5%** |
| ETS (suavização exponencial) | 53,0% | 247,0 | −26,2% | 81,3% |
| Média móvel de 8 semanas | 54,1% | 252,3 | −5,3% | 81,5% |
| Último valor | 66,0% | 307,5 | +1,4% | 79,5% |
| Mesma semana do ano anterior | 73,7% | 343,6 | +21,2% | 81,2% |

- **WAPE**: soma dos erros absolutos dividida pelo volume vendido. **Viés** negativo: previu menos do que vendeu.
- **Por produto**: o LightGBM do app erra menos que a média móvel em 36 dos 61 produtos que passaram pelo teste. O WAPE mediano por produto é 48%, contra 53%.
- **Por horizonte**: na primeira semana o LightGBM empata com a média móvel (54,8% e 54,7%) e perde para o ETS (49,7%). O ganho sobre a média móvel aparece da segunda à quarta.
- **Cobertura na validação**: 74,9% para um alvo de 80%, em 7 das 8 janelas (a primeira não tem erros anteriores para calibrar). Os intervalos são um pouco estreitos.

![Diferença de WAPE por produto](reports/figuras/ganho_por_produto.png)

**Leitura prática:** um erro de 51% por produto e semana é alto. A demanda tem pedidos de atacado que multiplicam a semana por 5 ou 10, e nada na base os antecipa. A média móvel é uma alternativa defensável, mais simples de manter. O maior valor do projeto para a compra está em medir o erro e transformá-lo em estoque de segurança.

Tabelas completas em [`reports/`](reports), inclusive por produto, janela e horizonte.

## Como rodar

Requer Python 3.12 ou mais recente. No Linux ou macOS:

```bash
git clone https://github.com/GabrielUlhoa/previsao-demanda.git
cd previsao-demanda
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install --no-deps -e .
```

**Só abrir o app** (usa os resultados já versionados em `sample_data/`):

```bash
streamlit run app/app.py
```

Abre em http://localhost:8501. Para outra porta, acrescente `--server.port 8513`.

O LightGBM usa a biblioteca OpenMP do sistema. Se a importação falhar, instale `libgomp1` (Debian/Ubuntu) ou `libomp` (macOS, via Homebrew).

**Refazer tudo a partir dos dados originais** (baixa 45 MB; alguns minutos):

```bash
previsao-demanda tudo
```

As etapas também rodam separadas, nesta ordem: `preparar`, `validar`, `teste-final`, `prever`, `figuras`.

**Testes, lint, notebook e experimentos:**

```bash
pytest
ruff check .
jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploracao.ipynb   # requer "preparar"
mlflow ui --backend-store-uri sqlite:///data/mlflow.db --port 5000                  # requer "validar"
```

## Dados e regras de limpeza

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), do UCI (Chen, D., 2012, DOI 10.24432/C5CG6D, licença CC BY 4.0). Transações de um varejista britânico de presentes, de 01/12/2009 a 09/12/2011. O download é conferido por hash.

| Regra | Linhas afetadas | Motivo |
|---|---:|---|
| Período repetido nas duas abas | 22.523 | 1 a 9/12/2010 aparece nas duas; contaria em dobro |
| Linhas idênticas na mesma fatura | 11.812 | Tratadas como duplicação de registro. Pode haver casos legítimos; são 0,3% das unidades |
| Código que não é produto | 5.980 | Frete, taxas, ajustes, vales e testes. Produto = 5 dígitos e até 2 letras. Saem também cerca de 30 itens `DCGS`, de volume desprezível |
| Faturas com prefixo `C` | 17.914 | Cancelamentos e devoluções não são vendas |
| Quantidade ≤ 0 fora de cancelamento | 3.362 | Baixas de estoque, perdas e correções |
| Preço ≤ 0 | 2.566 | Brindes, amostras e acertos |
| Venda cancelada na mesma semana | 3.077 | Abatida da venda. Ex.: 74.215 unidades canceladas 16 minutos depois, em 18/01/2011 |

- **Devolução em semana posterior não reduz a venda original.** A demanda existiu, e corrigir o passado usaria informação que ainda não se tinha.
- **Semanas incompletas** (a primeira e a última) são descartadas. Restam 104 semanas, de segunda a domingo.
- **Semana sem venda vale zero**, inclusive entre Natal e Ano-Novo, quando a loja não faturou nada nos dois anos.

## Como a avaliação evita se enganar

```mermaid
flowchart LR
    A[Limpeza e painel semanal] --> B[8 janelas de validação]
    B --> C[Escolha do modelo e trava da configuração]
    C --> D[3 janelas de teste, uso único]
    D --> E[Previsão, intervalos e app]
```

- **Janelas deslizantes.** Em cada uma, o modelo é treinado de novo com as 52 semanas anteriores e prevê as 4 seguintes. Cada semana é avaliada uma vez.
- **Sem vazamento.** Toda feature é calculada depois de cortar o painel na data da previsão. [`tests/test_vazamento.py`](tests/test_vazamento.py) troca o futuro por valores absurdos e exige que seleção, features, treino e previsões não mudem.
- **A lista de produtos também é refeita em cada janela**, só com o passado. Escolher os campeões do período inteiro seria vazamento.
- **Teste usado uma vez.** O código recusa rodar o teste se os parâmetros de `config.py` mudarem. Repetir com os mesmos apenas reproduz os números. A trava não detecta mudanças no código das features ou da limpeza; para isso vale o histórico do Git, em que a validação foi registrada antes do teste. Outra ressalva: ao conferir a limpeza, vi o total semanal da loja no período todo, sem abrir por produto nem usar isso nas escolhas.

## Decisões técnicas

| Decisão | Por quê |
|---|---|
| App usa o menor WAPE **entre modelos com viés de até 10%** | A versão L1 teve WAPE melhor na validação (54,3% contra 56,7%), mas previa 24% a menos. Quem repõe estoque com ela compra de menos. A regra foi fixada depois de ver a validação e antes do teste |
| Um LightGBM para todos os produtos | Cada produto tem poucas semanas. Dividir pela venda média recente permite aprender com 150 produtos juntos |
| Previsão direta por horizonte | Evita realimentar o modelo com as próprias previsões |
| ETS em log, sem sazonalidade | Há menos de dois ciclos anuais no treino, pouco para estimar 52 índices |
| Ano anterior como referência simples e feature | É o máximo que o histórico permite. Sozinho, foi a pior referência |
| Intervalos pelos erros de janelas já concluídas | Não supõe distribuição normal e serve a qualquer modelo |
| Estoque de segurança pelo erro **da soma** das semanas | Somar os limites semanais exageraria a compra, pois parte dos erros se compensa |

As features são lags de 0 a 7 semanas, médias móveis de 4 a 26, dispersão, proporção de zeros, idade do produto, ritmo da loja, mês, feriados britânicos, semanas até o Natal e a mesma época do ano anterior.

## Sugestão de estoque

```text
estoque-alvo = demanda prevista no prazo de entrega + intervalo entre compras + estoque de segurança
compra       = estoque-alvo − (estoque atual + já pedido), arredondada para cima no lote
```

O nível de serviço escolhe o quantil dos erros históricos. Todas as premissas são ajustáveis no app.

**O estoque-alvo entrega o que promete?** Em média, quase. Simulando cada janela só com erros de janelas anteriores:

| Semanas cobertas | Alvo 80% | Alvo 90% | Alvo 95% |
|---:|---:|---:|---:|
| 1 | 79,0% | 89,0% | 94,2% |
| 2 | 75,2% | 87,8% | 92,8% |
| 3 | 77,2% | 88,6% | 94,0% |
| 4 | 77,8% | 88,6% | 91,8% |

A média esconde variação: com alvo de 90%, as janelas foram de 52% (com pouco histórico de erros) a 100%, e a última do teste, na alta de novembro, ficou entre 76% e 88%.

## Limitações

- **Venda observada não é demanda.** Se o produto faltou, a venda foi menor que a procura, e a base não informa estoque. O modelo aprende essa queda como se fosse falta de interesse. O app oferece um ajuste manual; a solução real é registrar rupturas.
- **Só há um ciclo anual completo antes do teste.** Efeitos de Natal são incertos, e a previsão final cai justamente em dezembro, época que nenhuma janela avaliou.
- **Semana de 26/12 prevista como zero** por regra, com base em apenas dois anos.
- **O estoque de segurança usa erros de todos os produtos juntos**, na proporção do volume recente. Fica folgado para produtos estáveis e apertado para os muito irregulares. Também não diminui quando a demanda está caindo, como no fim de dezembro; o app avisa quando o período chega lá.
- **Três janelas de teste são poucas.** O intervalo da diferença considera a variação entre produtos, não entre épocas.
- Preço futuro, promoções, custo de falta e custo de estoque não entram na conta.
- Os dados são de 2009 a 2011 e de uma única loja.

## Estrutura

```text
src/previsao_demanda/   limpeza, features, modelos, validação, intervalos, estoque e CLI
app/                    app Streamlit e folha de estilo
.streamlit/             cores do app
notebooks/              análise exploratória
tests/                  limpeza, vazamento, métricas, estoque, trava do teste e app
reports/                métricas e figuras geradas pela execução
sample_data/            histórico e previsões dos 50 produtos, usados pelo app
```
