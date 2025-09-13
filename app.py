# -*- coding: utf-8 -*-

# --- Importação das Bibliotecas Necessárias ---
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime
import time

# --- Configuração da Página ---
# Define o layout da página para o modo 'wide', aproveitando toda a largura da tela.
st.set_page_config(layout="wide")

# --- Carregamento e Cache dos Dados (VERSÃO CORRIGIDA) ---
@st.cache_data
def load_data():
    """
    Carrega e processa os dados dos arquivos .parquet.
    Esta versão garante que o merge entre sales e customers seja feito corretamente.
    """
    with st.spinner("Carregando e processando os dados... Isso pode levar alguns minutos na primeira execução."):
        try:
            # Carrega os dois principais arquivos de dados gerados pelos notebooks.
            df_customers = pd.read_parquet('./data/04_output/customers.parquet')
            df_sales = pd.read_parquet('./data/04_output/sales.parquet')
            
            # Unifica os dados de vendas com os dados dos clientes.
            # O sufixo '_cust' é adicionado a colunas com o mesmo nome que vêm do df_customers.
            df_full = pd.merge(df_sales, df_customers, on='id_cliente', suffixes=('', '_cust'))
            
            # Remove colunas duplicadas que podem ser criadas pelo merge, mantendo as originais.
            df_full = df_full[[col for col in df_full.columns if not col.endswith('_cust')]]
            
            return df_full

        except FileNotFoundError as e:
            st.error(
                f"🚨 ERRO: Arquivo não encontrado! 🚨\n"
                f"Detalhe: {e}\n"
                "Verifique se a pasta 'data/04_output' está no lugar certo e se os notebooks foram executados."
            )
            return None

# --- Definições das Páginas do Dashboard ---

def show_customer_360_page(df):
    """
    Exibe a página "Visão 360° do Cliente", consolidando todas as informações.
    """
    st.title("👤 Visão 360° do Cliente")
    st.markdown("Uma visão completa dos insights, cluster e previsões para um cliente específico.")

    df_customers_unique = df.drop_duplicates(subset=['id_cliente'])
    
    selected_customer_name = st.selectbox(
        "Selecione um cliente para análise:",
        options=sorted(df_customers_unique['nome_cliente'].unique())
    )

    if selected_customer_name:
        customer_data = df_customers_unique[df_customers_unique['nome_cliente'] == selected_customer_name].iloc[0]
        
        st.header(f"Análise de {customer_data['nome_cliente']}")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("Perfil do Cliente")
            st.metric(label="Segmento (Persona)", value=customer_data['segmento'])
            st.info(f"Este cliente pertence ao grupo '{customer_data['segmento']}', com base em seu comportamento de compras (RFM).")

        with col2:
            st.subheader("Previsão de Compra")
            st.metric(label="Prob. de Compra em 7 Dias", value=f"{customer_data['prob_compra_7d']:.0%}")
            st.metric(label="Prob. de Compra em 30 Dias", value=f"{customer_data['prob_compra_30d']:.0%}")
            st.warning(f"O modelo XGBoost indica uma probabilidade de {customer_data['prob_compra_30d']:.0%} de este cliente realizar uma nova compra no próximo mês.")

        with col3:
            st.subheader("Recomendação")
            st.metric(label="Próximo Trecho Sugerido", value=customer_data['sugestao_prox_trecho'])
            st.success(f"Com base em seu perfil, a recomendação de próximo trecho é **{customer_data['sugestao_prox_trecho']}**.")

        with st.expander("Ver Histórico de Compras Detalhado"):
            customer_history = df[df['nome_cliente'] == selected_customer_name]
            st.metric("Total Gasto (Lifetime Value)", f"R$ {customer_history['valor_venda'].sum():,.2f}")
            colunas_historico = ['data_venda', 'trecho_alias', 'valor_venda', 'tipo_viagem', 'viaja_sozinho']
            st.dataframe(customer_history[colunas_historico])

def show_segmentation_page(df):
    """
    Exibe a página do Protótipo 1: Dashboard de Segmentação de Clientes.
    """
    st.title("📈 Dashboard de Segmentação de Clientes")
    st.markdown("Analise os perfis de clientes para criar estratégias de marketing e vendas mais eficazes.")

    today = datetime.now()
    rfv_df = df.groupby('id_cliente').agg(
        recencia=('data_venda', lambda date: (today - date.max()).days),
        frequencia=('data_venda', 'count'),
        valor_total=('valor_venda', 'sum')
    ).reset_index()
    
    customer_info = df[['id_cliente', 'nome_cliente', 'segmento']].drop_duplicates()
    rfv_df = pd.merge(rfv_df, customer_info, on='id_cliente')

    st.sidebar.header("Filtros")
    segment_options = sorted(rfv_df['segmento'].unique())
    selected_segments = st.sidebar.multiselect("Selecione os Segmentos", options=segment_options, default=segment_options)
    
    filtered_rfv_df = rfv_df[rfv_df['segmento'].isin(selected_segments)]
    filtered_rfv_df['valor_tamanho_plot'] = filtered_rfv_df['valor_total'].clip(lower=0)

    total_clientes = filtered_rfv_df['id_cliente'].nunique()
    receita_total = filtered_rfv_df['valor_total'].sum()
    ticket_medio = receita_total / total_clientes if total_clientes > 0 else 0

    col1, col2, col3 = st.columns(3)
    col1.metric("Clientes Ativos", f"{total_clientes}", "no período")
    col2.metric("Receita Total Gerada", f"R$ {receita_total:,.2f}")
    col3.metric("Ticket Médio por Cliente", f"R$ {ticket_medio:,.2f}")
    st.markdown("---")

    col1, col2 = st.columns([2, 1]) 
    with col1:
        st.subheader("Visualização dos Segmentos (Recência vs Frequência)")
        fig = px.scatter(
            filtered_rfv_df, x='recencia', y='frequencia',
            size='valor_tamanho_plot', color='segmento',
            hover_name='nome_cliente', size_max=60,
            title="Posicionamento de Clientes por RFV"
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Resumo por Segmento")
        segment_summary = filtered_rfv_df.groupby('segmento')['valor_total'].sum().sort_values(ascending=False)
        st.dataframe(segment_summary)
        if not segment_summary.empty:
            st.markdown("#### 💡 Insights Rápidos")
            top_segment = segment_summary.idxmax()
            st.info(f"O segmento **{top_segment}** é o mais valioso, representando a maior parte da receita.")

    st.subheader("Detalhes dos Clientes no Segmento")
    st.dataframe(filtered_rfv_df[['nome_cliente', 'segmento', 'recencia', 'frequencia', 'valor_total']])

def show_opportunities_page(df):
    """
    Exibe a página do Protótipo 2: Radar de Oportunidades de Venda (VERSÃO FINAL).
    """
    st.title("🎯 Radar de Oportunidades de Venda")
    st.markdown("Identifique proativamente quais clientes abordar e o que oferecer.")

    st.sidebar.header("Filtros de Prospecção")
    
    prediction_model = st.sidebar.selectbox("Filtrar por probabilidade de compra em:", ['30 dias', '7 dias'])
    prob_column = 'prob_compra_30d' if prediction_model == '30 dias' else 'prob_compra_7d'
    
    prob_threshold = st.sidebar.slider(f"Mostrar clientes com probabilidade ({prediction_model}) acima de:", 0, 100, 50, 5) / 100.0

    df_customers_unique = df.drop_duplicates(subset=['id_cliente'])
    
    opportunities_df = df_customers_unique[df_customers_unique[prob_column] >= prob_threshold]
    
    # --- FILTRO REATIVADO ---
    # Agora que o notebook 05 rodou, podemos filtrar para mostrar apenas clientes com recomendações válidas.
    opportunities_df = opportunities_df[opportunities_df['sugestao_prox_trecho'] != "Aguardando recomendação"]
    
    opportunities_df = opportunities_df.sort_values(by=prob_column, ascending=False)
    
    st.header(f"⚡ Encontramos {len(opportunities_df)} clientes acionáveis com alta chance de comprar (nos próximos {prediction_model})!")
    st.subheader("Lista de Clientes Prioritários")
    
    new_prob_column_name = f"Prob. Compra ({prediction_model})"
    opportunities_df_display = opportunities_df.rename(columns={prob_column: new_prob_column_name})

    colunas_display = ['nome_cliente', 'segmento', new_prob_column_name, 'sugestao_prox_trecho']
    
    st.dataframe(
        opportunities_df_display[colunas_display],
        use_container_width=True,
        column_config={
            new_prob_column_name: st.column_config.ProgressColumn(
                "Probabilidade de Compra",
                format="%.0f%%",
                min_value=0,
                max_value=1,
            ),
        }
    )

def show_executive_summary_page(df):
    """
    Exibe a página do Protótipo 3: Resumo Executivo Estratégico.
    """
    st.title("📊 Resumo Executivo - ClickPlus")
    st.markdown(f"Relatório gerado em: **{datetime.now().strftime('%d/%m/%Y %H:%M')}**")
    
    df_customers_unique = df.drop_duplicates(subset=['id_cliente'])
    
    if 'valor_venda' in df.columns and 'prob_compra_30d' in df_customers_unique.columns:
        avg_purchase_value = df.groupby('id_cliente')['valor_venda'].mean()
        df_pred = pd.merge(df_customers_unique, avg_purchase_value.rename('valor_medio_compra'), on='id_cliente', how='left')
        receita_preditiva = (df_pred['valor_medio_compra'].fillna(0) * df_pred['prob_compra_30d']).sum()
    else:
        receita_preditiva = 0

    clientes_em_risco = df_customers_unique[df_customers_unique['segmento'] == 'Em Risco']['id_cliente'].nunique()
    segment_sales = df.groupby('segmento')['valor_venda'].sum()
    top_segment = segment_sales.idxmax() if not segment_sales.empty else "N/A"

    col1, col2, col3 = st.columns(3)
    col1.metric("Receita Preditiva (Próximo Mês)", f"R$ {receita_preditiva:,.0f}", delta="Estimativa", delta_color="off")
    col2.metric("Clientes em Risco de Churn", f"{clientes_em_risco}", help="Clientes no segmento 'Em Risco'.")
    col3.metric("Segmento Mais Valioso", top_segment, help=f"Segmento que mais gerou receita: R$ {segment_sales.max():,.0f}")

    st.markdown("---")
    st.subheader("Análise Estratégica")
    st.markdown(
        f"""
        - **Visão Geral:** Nossa análise preditiva estima uma receita de **R$ {receita_preditiva:,.2f}** no próximo ciclo de vendas.
        - **Foco Principal:** O segmento **'{top_segment}'** continua sendo o motor de crescimento.
        - **Ponto de Atenção:** Identificamos **{clientes_em_risco} clientes** no segmento 'Em Risco'. Uma campanha de reengajamento é recomendada.
        """
    )

    with st.expander("Ver detalhamento da Receita por Segmento"):
        st.bar_chart(segment_sales)

# --- Função Principal que Executa o App ---
def main():
    """
    Função principal que organiza e renderiza as páginas do Streamlit.
    """
    df = load_data() 

    if df is not None:
        st.sidebar.title("ClickPlus")
        page_selection = st.sidebar.radio(
            "Navegue pelos Protótipos",
            ["Visão 360° do Cliente", "Dashboard de Segmentação", "Radar de Oportunidades", "Resumo Executivo"]
        )

        if page_selection == "Dashboard de Segmentação":
            show_segmentation_page(df)
        elif page_selection == "Radar de Oportunidades":
            show_opportunities_page(df)
        elif page_selection == "Resumo Executivo":
            show_executive_summary_page(df)
        elif page_selection == "Visão 360° do Cliente":
            show_customer_360_page(df)

if __name__ == "__main__":
    main()

