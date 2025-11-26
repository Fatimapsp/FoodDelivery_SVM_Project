import pandas as pd

# Configuração para mostrar mais colunas no terminal do PyCharm e não cortar linhas
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

print("--- INICIANDO PROCESSAMENTO DE DADOS ---")

#CARREGAMENTO COM SUPORTE A ACENTOS
print("1. Lendo arquivos CSV...")
try:
    df_channels = pd.read_csv('channels.csv', encoding='latin-1')
    df_deliveries = pd.read_csv('deliveries.csv', encoding='latin-1')
    df_drivers = pd.read_csv('drivers.csv', encoding='latin-1')
    df_hubs = pd.read_csv('hubs.csv', encoding='latin-1')
    df_orders = pd.read_csv('orders.csv', encoding='latin-1')
    df_payments = pd.read_csv('payments.csv', encoding='latin-1')
    df_stores = pd.read_csv('stores.csv', encoding='latin-1')
    print("   -> SUCESSO: Todos os arquivos foram carregados!")
except FileNotFoundError as e:
    print(f"   ERRO: O arquivo não foi encontrado: {e}")
    print("   Certifique-se que os arquivos .csv estão na mesma pasta do main.py")
    exit()

#MERGE (JUNÇÃO DAS TABELAS)
print("2. Unificando as tabelas (Criando o Dataset Mestre)...")

#Começamos com a tabela (Pedidos)
df = df_orders.copy()

#Enriquecendo com as Dimensões
df = df.merge(df_channels, on='channel_id', how='left')
df = df.merge(df_stores, on='store_id', how='left')
df = df.merge(df_hubs, on='hub_id', how='left')
df = df.merge(df_payments, on='payment_order_id', how='left')

#left_on e right_on para entregas
df = df.merge(df_deliveries, left_on='delivery_order_id', right_on='delivery_order_id', how='left')

#O Driver vem da tabela de entregas
df = df.merge(df_drivers, on='driver_id', how='left')

#VERIFICAÇÃO E RESPOSTAS
print("\n" + "="*50)
print("       RELATÓRIO DE DADOS PARA ANÁLISE")
print("="*50)

#PERGUNTA 1: Quantidade total de dados
print(f"\n[1] TOTAL DE LINHAS (PEDIDOS): {df.shape[0]}")

#PERGUNTA 2: Análise de Nulos
print("\n[2] ANÁLISE DE DADOS FALTANTES (NULOS):")
cols_check = ['driver_modal', 'delivery_distance_meters', 'order_status']
print(df[cols_check].isnull().sum())

#PERGUNTA 3: Distribuição do Target (Desbalanceamento)
print("\n[3] DISTRIBUIÇÃO DAS CLASSES (O Desafio do SVM):")
print(df['order_status'].value_counts())

print("\n" + "="*50)
print("FIM DA EXECUÇÃO")