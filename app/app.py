"""App de reposição. Rodar com: streamlit run app/app.py"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from previsao_demanda import config
from previsao_demanda.estoque import sugerir
from previsao_demanda.metricas import resumir
from previsao_demanda.modelos import NOMES

AZUL, LARANJA, CINZA = "#2F4C8A", "#8E1E17", "#9E794E"  # lápis-lazúli, carmim, siena
PERGAMINHO, TINTA = "#F3EAD6", "#2B2118"

st.set_page_config(page_title="Previsão de demanda", layout="wide")

ESTILO = Path(__file__).with_name("estilo.css").read_text(encoding="utf-8")
st.markdown(f"<style>{ESTILO}</style>", unsafe_allow_html=True)


@st.cache_data
def carregar(versao: float) -> dict[str, pd.DataFrame]:
    """``versao`` é a data do arquivo: refazer a previsão invalida o cache."""
    pasta = config.AMOSTRA
    texto = {"codigo": str}
    return {
        "produtos": pd.read_csv(pasta / "produtos.csv", dtype=texto),
        "historico": pd.read_csv(pasta / "historico.csv", index_col="semana", parse_dates=True),
        "previsao": pd.read_csv(pasta / "previsao.csv", dtype=texto, parse_dates=["semana"]),
        "avaliacao": pd.read_csv(pasta / "avaliacao.csv", dtype=texto, parse_dates=["semana"]),
        "erros": pd.read_csv(pasta / "erros_acumulados.csv"),
    }


def num(valor: float, casas: int = 0) -> str:
    """Número no formato brasileiro."""
    return f"{valor:,.{casas}f}".translate(str.maketrans(",.", ".,"))


arquivo = config.AMOSTRA / "previsao.csv"
if not arquivo.exists():
    st.error("Previsões não encontradas. Rode `previsao-demanda tudo` e recarregue a página.")
    st.stop()
d = carregar(arquivo.stat().st_mtime)
nomes = d["produtos"].set_index("codigo")["descricao"]

st.title("Previsão de demanda e reposição")

with st.sidebar:
    codigo = st.selectbox(
        "Produto", nomes.index, format_func=lambda c: f"{nomes[c].capitalize()} ({c})"
    )
    st.subheader("Premissas de estoque")
    estoque_atual = st.number_input("Estoque atual (un.)", min_value=0, value=0, step=10)
    em_pedido = st.number_input("Já pedido ao fornecedor (un.)", min_value=0, value=0, step=10)
    prazo = st.slider("Prazo de entrega (semanas)", 1, config.HORIZONTE - 1, 2)
    # Mantém a escolha ao mudar o prazo; só reduz se passar do limite.
    maximo = config.HORIZONTE - prazo
    st.session_state["revisao"] = min(st.session_state.get("revisao", 1), maximo)
    revisao = st.slider(
        "Intervalo entre compras (semanas)",
        0,
        maximo,
        key="revisao",
        help="Prazo e intervalo somam no máximo 4 semanas, o alcance da previsão.",
    )
    nivel = st.slider(
        "Nível de serviço",
        50,
        99,
        90,
        format="%d%%",
        help="Chance desejada de atravessar o período sem faltar produto.",
    )
    lote = st.number_input("Tamanho do lote (un.)", min_value=1, value=1)
    ajuste = st.slider(
        "Demanda não registrada por falta de estoque",
        0,
        50,
        0,
        format="+%d%%",
        help="A base só tem vendas. Se o produto faltou, a demanda real foi maior.",
    )

previsao = d["previsao"][d["previsao"]["codigo"] == codigo].sort_values("h")
historico = d["historico"][codigo]
sugestao = sugerir(
    previsao["previsto"].to_numpy(),
    d["erros"].loc[d["erros"]["h"] == prazo + revisao, "erro_acumulado"].to_numpy(),
    float(previsao["escala"].iloc[0]),
    nivel / 100,
    prazo,
    revisao,
    estoque_atual,
    em_pedido,
    int(lote),
    ajuste / 100,
)

st.header(nomes[codigo].capitalize())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Sugestão de compra", f"{num(sugestao.comprar)} un.")
c2.metric(f"Demanda prevista ({prazo + revisao} sem.)", f"{num(sugestao.demanda_prevista)} un.")
c3.metric("Estoque de segurança", f"{num(sugestao.estoque_seguranca)} un.")
c4.metric("Estoque-alvo", f"{num(sugestao.estoque_alvo)} un.")
st.caption(
    f"Compra = estoque-alvo ({num(sugestao.estoque_alvo)}) − estoque atual e já pedido "
    f"({num(sugestao.posicao)}), arredondada para cima em lotes de {num(lote)}."
)
fim_do_periodo = previsao["semana"].iloc[prazo + revisao - 1]
if fim_do_periodo.month == 12 and fim_do_periodo.day >= 12:
    st.warning(
        "O período termina perto do Natal, quando a venda cai rápido. Nenhum teste cobriu essa "
        "época e o estoque de segurança não diminui com a queda: a sugestão pode estar alta, "
        "sobretudo para itens natalinos."
    )

mostrar_avaliacao = st.toggle("Mostrar o que o modelo teria previsto no passado")
fig = go.Figure()
fig.add_scatter(
    x=historico.index, y=historico, name="Vendas", line={"color": AZUL, "width": 2},
    hovertemplate="%{y:,.0f} un.",
)  # fmt: skip
if mostrar_avaliacao:
    passado = d["avaliacao"][d["avaliacao"]["codigo"] == codigo].sort_values("semana")
    # Lacunas quando o produto não estava entre os mais vendidos na época.
    passado = passado.set_index("semana")["previsto"].reindex(historico.index)
    fig.add_scatter(
        x=passado.index, y=passado, name="Previsto na época",
        line={"color": CINZA, "width": 2, "dash": "dot"}, hovertemplate="%{y:,.0f} un.",
    )  # fmt: skip
fig.add_scatter(
    x=pd.concat([previsao["semana"], previsao["semana"][::-1]]),
    y=np.concatenate([previsao["superior"], previsao["inferior"][::-1]]),
    mode="lines", fill="toself",
    fillcolor="rgba(192,149,83,0.28)", line={"width": 0}, hoverinfo="skip",
    name=f"Intervalo de {config.COBERTURA:.0%}",
)  # fmt: skip
fig.add_scatter(
    x=previsao["semana"], y=previsao["previsto"], name="Previsão", mode="lines+markers",
    line={"color": LARANJA, "width": 2}, hovertemplate="%{y:,.0f} un.",
)  # fmt: skip
fig.update_layout(
    height=420,
    margin={"l": 12, "r": 12, "t": 40, "b": 12},
    paper_bgcolor=PERGAMINHO,
    plot_bgcolor=PERGAMINHO,
    font={"family": "EB Garamond, Georgia, serif", "color": TINTA},
    hovermode="x unified",
    separators=",.",
    legend={"orientation": "h", "y": 1.1, "x": 0},
    yaxis={"title": "Unidades por semana", "rangemode": "tozero", "tickformat": ",.0f"},
    xaxis={
        "tickformat": "%m/%Y",
        "hoverformat": "semana de %d/%m/%Y",
        # Abre no último ano; arrastar ou dar duplo clique mostra o resto.
        "range": [historico.index[-56], previsao["semana"].iloc[-1] + pd.Timedelta(days=7)],
    },
)
st.plotly_chart(fig, width="stretch")

esquerda, direita = st.columns(2)
with esquerda:
    st.subheader("Próximas 4 semanas")
    st.dataframe(
        pd.DataFrame(
            {
                "Semana de": previsao["semana"].dt.strftime("%d/%m/%Y"),
                "Previsão": previsao["previsto"].map(num),
                "Mínimo": previsao["inferior"].map(num),
                "Máximo": previsao["superior"].map(num),
            }
        ),
        hide_index=True,
        width="stretch",
    )
    if (previsao["previsto"] == 0).any():
        st.caption("Previsão zero entre Natal e Ano-Novo: a loja não faturou nessa semana em 2009 "
                   "nem em 2010.")  # fmt: skip
with direita:
    st.subheader("Quanto confiar neste produto")
    avaliacao = d["avaliacao"][d["avaliacao"]["codigo"] == codigo]
    if len(avaliacao):
        r = resumir(avaliacao)
        m1, m2, m3 = st.columns(3)
        m1.metric("Erro (WAPE)", f"{num(r['wape'] * 100)}%")
        m2.metric("Erro médio (MAE)", f"{num(r['mae'])} un.")
        m3.metric("Viés", f"{num(r['vies'] * 100)}%")
        st.caption(
            f"Medido em {len(avaliacao)} semanas que o modelo não conhecia. "
            "Viés negativo: previu menos do que vendeu."
        )
    else:
        st.info("Este produto entrou há pouco entre os mais vendidos e ainda não tem avaliação.")

with st.expander("Como ler estes números"):
    st.markdown(
        f"""
- **Modelo em uso:** {NOMES[previsao["modelo"].iloc[0]]}, escolhido na validação temporal.
- **Vendas não são demanda.** Quando falta estoque, a venda cai e a demanda não. A base não informa
  rupturas, então a previsão pode estar baixa para produtos que faltaram. Use o ajuste na lateral.
- **Estoque de segurança:** vem dos erros reais do modelo em todos os produtos avaliados, na soma
  das semanas de prazo mais intervalo. Não supõe distribuição normal.
- **Dados:** Online Retail II (UCI), até {historico.index[-1] + pd.Timedelta(days=6):%d/%m/%Y}.
"""
    )
