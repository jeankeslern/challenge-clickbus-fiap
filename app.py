import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime, timedelta

# --- MODIFICAÇÃO 1: A função de dados mockados não é mais necessária ---
# A função generate_fake_data() pode ser mantida para referência, mas não será chamada.

# Configuração da página para o modo wide
st.set_page_config(layout="wide")

@st.cache_data
def load_data():
    """
    Carrega os dados REAIS gerados pelos seus notebooks de análise.
    """
    # --- MODIFICAÇÃO 2: Caminhos ajustados para a pasta 04_output ---
    # Garantindo que o app carregue os arquivos corretos que você gerou.
    df_customers = pd.read_parquet('./data/04_output/customers.parquet')
    df_sales = pd.read_parquet('./data/04_output/sales.parquet')
    
    # Combina os dados de vendas com os dados dos clientes
    df_full = pd.merge(df_sales, df_customers, on='id_cliente')
    
    return df_full

def show_segmentation_page(df):
    """
    Exibe a página do Protótipo 1: Dashboard de Segmentação de Clientes.
    """
    st.title("📈 Dashboard de Segmentação de Clientes")
    st.markdown("Analise os perfis de clientes para criar estratégias de marketing e vendas mais eficazes.")

    # --- MODIFICAÇÃO 3: Lógica de Agregação (RFV) mais robusta ---
    # Calculamos o RFV a partir dos dados de vendas e depois juntamos com os dados de segmento
    today = datetime.now()
    rfv_df = df.groupby('id_cliente').agg(
        recencia=('data_venda', lambda date: (today - date.max()).days),
        frequencia=('data_venda', 'count'),
        valor_total=('valor_venda', 'sum')
    )
    
    # Pegamos as informações únicas de cliente (segmento, nome) para juntar
    customer_info = df[['id_cliente', 'nome_cliente', 'segmento']].drop_duplicates()
    
    # Juntamos o RFV calculado com as informações do cliente
    rfv_df = pd.merge(rfv_df, customer_info, on='id_cliente')

    # --- Barra Lateral de Filtros ---
    st.sidebar.header("Filtros")
    # Usamos os segmentos únicos do DataFrame para as opções
    segment_options = sorted(rfv_df['segmento'].unique())
    selected_segments = st.sidebar.multiselect(
        "Selecione os Segmentos",
        options=segment_options,
        default=segment_options
    )
    
    filtered_rfv_df = rfv_df[rfv_df['segmento'].isin(selected_segments)]

    # --- MODIFICAÇÃO 4: Correção do erro de valores negativos para o tamanho do gráfico ---
    # Cria uma nova coluna para o tamanho do plot, garantindo que não haja valores negativos.
    # O método .clip(lower=0) substitui qualquer valor negativo por 0.
    filtered_rfv_df['valor_tamanho_plot'] = filtered_rfv_df['valor_total'].clip(lower=0)

    # --- Métricas Chave ---
    total_clientes = filtered_rfv_df['id_cliente'].nunique()
    receita_total = filtered_rfv_df['valor_total'].sum()
    ticket_medio = receita_total / total_clientes if total_clientes > 0 else 0

    col1, col2, col3 = st.columns(3)
    col1.metric("Clientes Ativos", f"{total_clientes}", "no período")
    col2.metric("Receita Total Gerada", f"R$ {receita_total:,.2f}")
    col3.metric("Ticket Médio por Cliente", f"R$ {ticket_medio:,.2f}")
    
    st.markdown("---")

    # --- Gráficos e Tabelas ---
    col1, col2 = st.columns([2, 1]) 

    with col1:
        st.subheader("Visualização dos Segmentos (Recência vs Frequência)")
        fig = px.scatter(
            filtered_rfv_df,
            x='recencia',
            y='frequencia',
            size='valor_tamanho_plot', # <-- USAMOS A NOVA COLUNA AQUI
            color='segmento',
            hover_name='nome_cliente',
            size_max=60,
            title="Posicionamento de Clientes por RFV"
        )
        fig.update_layout(xaxis_title="Recência (dias desde a última compra)", yaxis_title="Frequência (nº de compras)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Resumo por Segmento")
        segment_summary = filtered_rfv_df.groupby('segmento')['valor_total'].sum().sort_values(ascending=False)
        st.dataframe(segment_summary)
        
        # --- Data Storytelling ---
        if not segment_summary.empty:
            st.markdown("#### 💡 Insights Rápidos")
            top_segment = segment_summary.idxmax()
            st.info(f"O segmento **{top_segment}** é o mais valioso, representando a maior parte da receita. Focar em ações de fidelidade para este grupo pode maximizar o retorno.")

    st.subheader("Detalhes dos Clientes no Segmento")
    st.dataframe(filtered_rfv_df)


def show_opportunities_page(df):
    """
    Exibe a página do Protótipo 2: Radar de Oportunidades de Venda.
    """
    st.title("🎯 Radar de Oportunidades de Venda")
    st.markdown("Identifique proativamente quais clientes abordar e o que oferecer.")

    # --- Barra Lateral de Filtros ---
    st.sidebar.header("Filtros de Prospecção")
    prob_threshold = st.sidebar.slider(
        "Mostrar clientes com probabilidade de compra acima de:",
        min_value=0, max_value=100, value=75, step=5
    ) / 100.0

    # Filtra clientes únicos com base na probabilidade
    df_customers_unique = df.drop_duplicates(subset=['id_cliente']).set_index('id_cliente')
    
    opportunities_df = df_customers_unique[df_customers_unique['prob_prox_compra'] >= prob_threshold]
    opportunities_df = opportunities_df.sort_values(by='prob_prox_compra', ascending=False)
    
    st.header(f"⚡ Encontramos {len(opportunities_df)} clientes com alta chance de comprar!")
    
    st.subheader("Lista de Clientes Prioritários")
    st.dataframe(
        opportunities_df[['nome_cliente', 'prob_prox_compra', 'segmento', 'sugestao_prox_produto', 'datas_prox_compra']],
        use_container_width=True
    )

    st.subheader("🔍 Análise Individual do Cliente")
    if not opportunities_df.empty:
        selected_customer = st.selectbox(
            "Selecione um cliente da lista para ver mais detalhes:",
            options=opportunities_df['nome_cliente']
        )
        
        with st.expander(f"Ver histórico de {selected_customer}"):
            customer_history = df[df['nome_cliente'] == selected_customer]
            st.metric("Total Gasto pelo Cliente", f"R$ {customer_history['valor_venda'].sum():,.2f}")
            
            # --- MODIFICAÇÃO 5: Alinhamento das colunas do histórico de compras ---
            # O dataset real não tem a coluna 'produto', então exibimos as colunas de rota que existem.
            colunas_reais_de_venda = ['data_venda', 'place_origin_departure', 'place_destination_departure', 'valor_venda']
            st.write("Histórico de Compras:")
            st.dataframe(customer_history[colunas_reais_de_venda])
    else:
        st.warning("Nenhum cliente atende ao critério de probabilidade selecionado.")


def show_executive_summary_page(df):
    """
    Exibe a página do Protótipo 3: Resumo Executivo Estratégico.
    """
    st.title("📊 Resumo Executivo - ClickPlus")
    st.markdown(f"Relatório gerado em: **{datetime.now().strftime('%d/%m/%Y %H:%M')}**")
    
    # --- Cálculos para KPIs ---
    df_customers_unique = df.drop_duplicates(subset=['id_cliente'])
    
    # Checagem para garantir que as colunas existem antes de calcular
    if 'valor_venda' in df_customers_unique.columns and 'prob_prox_compra' in df_customers_unique.columns:
        receita_preditiva = (df_customers_unique['valor_venda'].mean() * df_customers_unique['prob_prox_compra']).sum()
    else:
        receita_preditiva = 0

    clientes_em_risco = df_customers_unique[df_customers_unique['segmento'] == 'Em Risco']['id_cliente'].nunique()
    segment_sales = df.groupby('segmento')['valor_venda'].sum()
    top_segment = segment_sales.idxmax() if not segment_sales.empty else "N/A"

    # --- Métricas de Alto Impacto ---
    col1, col2, col3 = st.columns(3)
    col1.metric("Receita Preditiva (Próximo Ciclo)", f"R$ {receita_preditiva:,.0f}", delta="Estimativa", delta_color="off")
    col2.metric("Clientes em Risco de Churn", f"{clientes_em_risco}", help="Clientes no segmento 'Em Risco'.")
    col3.metric("Segmento Mais Valioso", top_segment, help=f"Segmento que mais gerou receita: R$ {segment_sales.max():,.0f}")

    st.markdown("---")

    # --- Análise Narrativa (Data Storytelling) ---
    st.subheader("Análise Estratégica")
    st.markdown(
        f"""
        - **Visão Geral:** Nossa análise preditiva estima uma receita de **R$ {receita_preditiva:,.2f}** no próximo ciclo de vendas.
        - **Foco Principal:** O segmento **'{top_segment}'** continua sendo o motor de crescimento. Estratégias de retenção para este grupo são cruciais.
        - **Ponto de Atenção:** Identificamos **{clientes_em_risco} clientes** no segmento 'Em Risco'. Uma campanha de reengajamento é recomendada.
        """
    )

    with st.expander("Ver detalhamento da Receita por Segmento"):
        st.bar_chart(segment_sales)

def main():
    """
    Função principal que organiza a aplicação Streamlit.
    """
    # --- MODIFICAÇÃO 1: Trocamos os dados FAKE pelos dados REAIS ---
    # df = generate_fake_data() # Linha de dados mockados desativada
    df = load_data() # Linha de carregamento de dados reais ATIVADA

    st.sidebar.title("ClickPlus")
    page_selection = st.sidebar.radio(
        "Navegue pelos Protótipos",
        ["Dashboard de Segmentação", "Radar de Oportunidades", "Resumo Executivo"]
    )

    if page_selection == "Dashboard de Segmentação":
        show_segmentation_page(df)
    elif page_selection == "Radar de Oportunidades":
        show_opportunities_page(df)
    elif page_selection == "Resumo Executivo":
        show_executive_summary_page(df)

if __name__ == "__main__":
    main()