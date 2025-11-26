import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Bibliotecas do Scikit-Learn para Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

# Configurações de exibição do Pandas
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

print("--- 1. CARREGAMENTO E PREPARAÇÃO DA BASE ---")

# Função para carregar dados
def load_data():
    try:
        # Usamos encoding='latin-1' para ler acentos corretamente
        # NÃO carregamos drivers, payments ou deliveries para evitar vazamento de dados futuros
        orders = pd.read_csv('orders.csv', encoding='latin-1')
        channels = pd.read_csv('channels.csv', encoding='latin-1')
        stores = pd.read_csv('stores.csv', encoding='latin-1')
        return orders, channels, stores
    except FileNotFoundError:
        print("ERRO CRÍTICO: Arquivos não encontrados na pasta.")
        print("Certifique-se que orders.csv, channels.csv e stores.csv estão aqui.")
        exit()

# Carregando os arquivos
df_orders, df_channels, df_stores = load_data()

# MERGE: Unificando apenas as tabelas
# Removemos tabelas que podem conter nulos viciados (ex: se cancelou, não tem pagamento)
print("Realizando Merges...")
df = df_orders.merge(df_channels, on='channel_id', how='left')
df = df.merge(df_stores, on='store_id', how='left')

# Filtrando apenas os status finais
df = df[df['order_status'].isin(['FINISHED', 'CANCELED'])].copy()

# Criando a variável alvo (1 = ENTREGUE, 0 = CANCELADO)
df['target'] = df['order_status'].apply(lambda x: 1 if x == 'FINISHED' else 0)

print(f"Total de Pedidos para Análise: {len(df)}")

print("\n--- 2. AMOSTRAGEM EQUILIBRADA (PARA O SVM RODAR) ---")
# O SVM demora muito com 400k linhas. Vamos pegar uma amostra balanceada.
# Isso também ajuda o modelo a aprender melhor sobre os cancelamentos.

df_entregues = df[df['target'] == 1]
df_cancelados = df[df['target'] == 0]

# Pegamos 10.000 de cada (ou o máximo disponível)
n_samples = 10000
sample_entregues = df_entregues.sample(n=min(len(df_entregues), n_samples), random_state=42)
sample_cancelados = df_cancelados.sample(n=min(len(df_cancelados), n_samples), random_state=42)

# Juntando as amostras
df_sample = pd.concat([sample_entregues, sample_cancelados])

print(f"Tamanho da Amostra de Treino: {len(df_sample)}")
print("Distribuição da Amostra:")
print(df_sample['order_status'].value_counts())

print("\n--- 3. ENGENHARIA DE FEATURES (DADOS REAIS) ---")

# 1. Tratamento da Hora: Converter para número e preencher vazios com 0
df_sample['order_created_hour'] = pd.to_numeric(df_sample['order_created_hour'], errors='coerce').fillna(0)

# 2. Seleção de Variáveis
# Estas são as únicas variáveis que o sistema sabe ANTES do cancelamento acontecer.
features_numericas = [
    'order_amount',         # O valor do pedido influencia? (ex: pedidos caros cancelam menos?)
    'order_delivery_fee'    # Taxa de entrega alta causa desistência?
]

features_categoricas = [
    'channel_type',         # O cliente do Marketplace cancela mais que o do App Próprio?
    'store_segment',        # Comida vs Mercado
    'order_created_hour'    # Pedidos da madrugada cancelam mais?
]

X = df_sample[features_numericas + features_categoricas]
y = df_sample['target']

# Divisão em Treino (70%) e Teste (30%)
# stratify=y garante que a proporção de cancelados seja a mesma no treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

print("\n--- 4. PIPELINE DE PRÉ-PROCESSAMENTO ---")

# Pipeline Numérico: Preenche nulos (Mediana) + Padronização (StandardScaler)
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Pipeline Categórico
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='UNKNOWN')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Juntando tudo no Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, features_numericas),
        ('cat', categorical_transformer, features_categoricas)
    ])

print("\n--- 5. TREINAMENTO DO MODELO (SVM) ---")

# Criando o Pipeline Final
# kernel='rbf': Para capturar padrões não-lineares complexos
# C=0.8: Regularização para evitar decorar os dados de treino
# class_weight='balanced': Dá mais peso para a classe minoritária (embora tenhamos balanceado a amostra, é boa prática)
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', SVC(kernel='rbf', C=0.8, gamma='scale', class_weight='balanced', random_state=42))
])

print("Iniciando treinamento... (Isso pode levar cerca de 1 minuto)")
model.fit(X_train, y_train)
print("-> Treinamento Concluído!")

print("\n--- 6. AVALIAÇÃO DE RESULTADOS ---")
y_pred = model.predict(X_test)

# Relatório Numérico
print("Relatório de Classificação:")
print(classification_report(y_test, y_pred, target_names=['CANCELADO', 'ENTREGUE']))

# Matriz de Confusão Visual
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Cancelado', 'Entregue'], yticklabels=['Cancelado', 'Entregue'])
plt.title('Matriz de Confusão - SVM')
plt.ylabel('Real')
plt.xlabel('Predito pelo Modelo')
plt.tight_layout()
plt.show()

print("\n--- ANÁLISE ---")
print("Se o score estiver entre 0.60 e 0.75: ÓTIMO. O modelo é realista.")
print("Ele está tentando prever comportamento humano apenas com preço, hora e tipo de loja.")