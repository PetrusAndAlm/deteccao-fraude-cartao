# Detecção de Fraude em Transações de Cartão de Crédito

Projeto desenvolvido para o desafio **Dados com Python e IA (DIO)**: um pipeline completo de Machine Learning para detecção de fraude em transações reais de cartão de crédito, cobrindo exploração dos dados, prevenção contra *data leakage*, comparação de algoritmos e estratégias de balanceamento, ajuste de limiar de decisão, otimização com `GridSearchCV` e explicabilidade com **SHAP**.

> **Nota sobre a base de dados:** o arquivo `creditcard.csv` ultrapassa o limite de 100 MB do GitHub e **não está versionado neste repositório**. O notebook [`deteccao_fraude_cartao.ipynb`](./deteccao_fraude_cartao.ipynb) carrega os dados diretamente da URL oficial:
> `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`

---

## 1. O Problema e por que o Desbalanceamento Muda a Avaliação

Em transações reais de cartão de crédito, a fraude é um evento raro. Na base utilizada (**284.807 transações** e **31 colunas**, sem valores nulos):

| Classe | Quantidade | Proporção |
| :--- | ---: | ---: |
| **Normal (`0`)** | 284.315 | 99,827% |
| **Fraude (`1`)** | 492 | 0,173% |

A proporção é de aproximadamente **1 fraude para cada 578 transações legítimas**. Por isso, **a acurácia engana**: neste projeto, um `DummyClassifier` que sempre prevê "normal" atingiu **99,83% de acurácia**, mas **Recall = 0,0000** na classe de fraude (deixou passar 100% das fraudes).

Por essa razão, toda a avaliação é focada na **classe de fraude (`1`)**:

- **Recall (Revocação):** entre todas as fraudes reais, quantas o modelo capturou? *(prioridade em fraude para reduzir prejuízos financeiros).*
- **Precisão (Precision):** entre todas as transações marcadas como fraude, quantas eram realmente fraude? *(evita bloqueios indevidos de clientes).*
- **F1-Score:** média harmônica entre Precisão e Recall.
- **PR-AUC (Average Precision):** área sob a curva Precisão × Recall — a métrica mais confiável em problemas fortemente desbalanceados, pois a curva ROC pode parecer otimista devido ao enorme volume de verdadeiros negativos.

---

## 2. Preparação dos Dados

As variáveis `V1` a `V28` já vêm transformadas por **PCA** para preservar a privacidade. As etapas aplicadas foram:

1. **Auditoria de qualidade:** verificação de valores nulos (`0` encontrados) e duplicatas exatas (`1.081` linhas, sendo `19` de fraude). As duplicatas foram **mantidas** por prudência, pois transações idênticas podem ocorrer legitimamente e removê-las sem chave única poderia descartar fraudes reais.
2. **Transformação logarítmica do valor:** criação de `Log_Amount = np.log1p(Amount)` para reduzir a forte assimetria à direita de `Amount` (mediana `22,00` vs. máximo `25.691,16`).
3. **Engenharia de atributos temporais:** criação das variáveis cíclicas da hora do dia (`Hour_sin` e `Hour_cos` a partir de `Time % 86400`) e do intervalo desde a transação anterior (`Time_diff`), removendo `Amount` e `Time` brutos (total de **32 features**).
4. **Separação estratificada (80/20):** `train_test_split(..., test_size=0.20, stratify=y, random_state=42)`:
   - **Treino:** 227.845 amostras (394 fraudes — 0,1729%)
   - **Teste:** 56.962 amostras (98 fraudes — 0,1720%)
5. **Padronização sem *data leakage*:** o `StandardScaler` foi ajustado **exclusivamente no conjunto de treino** (e encapsulado dentro de `Pipeline` / `ImbPipeline` nas etapas de reamostragem e validação cruzada).

---

## 3. Comparação entre os Modelos

Todos os modelos abaixo foram treinados e avaliados sobre o **mesmo conjunto de teste estratificado** (limiar padrão `0,50`), ordenados por **PR-AUC**:

| Modelo | Acurácia | Precisão (Fraude) | Recall (Fraude) | F1 (Fraude) | ROC-AUC | PR-AUC | Tempo (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (Weighted)** | 0,9988 | 0,6056 | 0,8776 | 0,7167 | 0,9809 | **0,8588** | 5,21 |
| **Random Forest (Balanced)** | 0,9993 | 0,7767 | 0,8163 | **0,7960** | 0,9796 | 0,8380 | 11,95 |
| **Regressão Logística (Padrão)** | 0,9992 | 0,8148 | 0,6735 | 0,7374 | 0,9605 | 0,7449 | 0,21 |
| **HistGradientBoosting (Balanced)** | 0,9957 | 0,2727 | 0,8878 | 0,4173 | 0,9734 | 0,7311 | 1,26 |
| **Regressão Logística (Balanced)** | 0,9730 | 0,0550 | 0,9082 | 0,1037 | 0,9722 | 0,7111 | 0,33 |
| **Dummy (Most Frequent)** | 0,9983 | 0,0000 | 0,0000 | 0,0000 | 0,5000 | 0,0017 | 0,01 |

### Undersampling vs. Oversampling (SMOTE)

Executado com `ImbPipeline` (reamostragem apenas no treino):

| Estratégia | Precisão (Fraude) | Recall (Fraude) | F1 (Fraude) | ROC-AUC | PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **RF + Sem Reamostragem (`balanced`)** | **0,8081** | 0,8163 | **0,8122** | 0,9734 | 0,8406 |
| **RF + SMOTE (1:1)** | 0,6412 | 0,8571 | 0,7336 | **0,9861** | **0,8455** |
| **RF + RandomUnderSampler (1:1)** | 0,0461 | **0,9184** | 0,0878 | 0,9737 | 0,7107 |
| **LogReg + SMOTE (1:1)** | 0,0525 | 0,9082 | 0,0993 | 0,9728 | 0,7171 |
| **LogReg + RandomUnderSampler (1:1)** | 0,0363 | **0,9184** | 0,0699 | 0,9783 | 0,5945 |

**Síntese:** o *undersampling* maximiza o recall (0,9184), mas derruba drasticamente a precisão (muitos falsos alarmes). O **SMOTE** e os **pesos de classe** (`class_weight='balanced'` / `scale_pos_weight`) preservam todas as transações legítimas e entregam equilíbrio muito superior em F1 e PR-AUC.

---

## 4. Limiar de Decisão Escolhido e Explicabilidade com SHAP

### Pipeline + `GridSearchCV` + Limiar de Decisão

O `Pipeline` (`StandardScaler` + `RandomForestClassifier(class_weight='balanced')`) foi otimizado com `GridSearchCV` usando `StratifiedKFold(n_splits=3)` e `scoring='recall'`. Os melhores hiperparâmetros encontrados foram:

- `max_depth = 8`, `min_samples_leaf = 3`, `n_estimators = 200`
- **Recall médio na validação cruzada:** `0,8325` (± `0,0269`)

Avaliação da variação do limiar de decisão no conjunto de teste (**98 fraudes reais**):

| Limiar | Precisão | Recall | F1 | Fraudes pegas (TP) | Fraudes perdidas (FN) | Falsos alarmes (FP) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0,20 | 0,1057 | 0,9082 | 0,1894 | 89 | 9 | 753 |
| **0,30** | **0,2536** | **0,8980** | **0,3955** | **88** | **10** | **259** |
| 0,40 | 0,3973 | 0,8878 | 0,5489 | 87 | 11 | 132 |
| **0,50** | **0,5120** | **0,8673** | **0,6439** | **85** | **13** | **81** |
| 0,60 | 0,6535 | 0,8469 | 0,7378 | 83 | 15 | 44 |
| 0,70 | 0,7524 | 0,8061 | 0,7783 | 79 | 19 | 26 |

**Limiar escolhido:** em um cenário antifraude focado em minimizar perdas financeiras (como no desafio), o limiar **`0,30`** cumpre o objetivo de elevar o **Recall de 0,8673 para 0,8980** (capturando **88 das 98 fraudes**, apenas 10 perdidas). Caso a operação precise reduzir bloqueios manuais, o notebook também mostra os pontos `0,60` e `0,70`, onde o F1-Score sobe para `0,7378` e `0,7783`, respectivamente.

### O que o SHAP mostrou

Aplicando `shap.TreeExplainer` no **XGBoost (Weighted)** sobre 1.098 transações do teste (todas as 98 fraudes + 1.000 transações normais):

- **Principais variáveis globais:** os gráficos *bar* e *beeswarm* confirmam a predominância de componentes PCA ligadas a padrões anômalos (como `V14`, `V10`, `V12`, `V17`, `V4` e `V11`), em sintonia com a importância nativa do Random Forest e do XGBoost.
- **Direção do impacto:** valores muito baixos de `V14`, `V10`, `V12` e `V17` empurram fortemente a previsão para fraude; já valores elevados de `V4` e `V11` aumentam o risco sinalizado.
- **Explicação individual (*waterfall*):** o notebook audita caso a caso, exibindo como cada feature contribuiu para classificar uma fraude verdadeira (TP, `p = 0,9996`) e uma transação legítima (TN, `p = 0,0004`).

---

## 5. O que Mudou em Relação ao que a Expert Fez

Em relação ao fluxo base apresentado nas aulas, este projeto incorporou as seguintes evoluções:

1. **Baseline ingênuo (`DummyClassifier`)** para demonstrar numericamente que 99,83% de acurácia equivale a 0% de detecção de fraude.
2. **Engenharia de atributos temporais e sequenciais** (`Hour_sin`, `Hour_cos` e `Time_diff`), além de `Log_Amount = np.log1p(Amount)`.
3. **Modelo adicional de *gradient boosting*** (`HistGradientBoostingClassifier` com `class_weight='balanced'`), ampliando o comparativo além de Regressão Logística, Random Forest e XGBoost.
4. **Experimento controlado de *undersampling* (`RandomUnderSampler`) vs. *oversampling* (`SMOTE`)** dentro de `ImbPipeline` (sem vazamento de dados para o teste).
5. **Random Forest levado para o `Pipeline` com `GridSearchCV`** (`scoring='recall'`) e **varredura completa de limiares** (de `0,10` a `0,90`), além da comparação explícita `0,50` vs. `0,30` com matrizes de confusão lado a lado.
6. **Explicabilidade SHAP aprofundada**, combinando gráficos globais (*bar* e *beeswarm*) e explicações locais (*waterfall* para TP e TN).

---

## 6. Uso de IA no Desenvolvimento

Ferramentas de Inteligência Artificial (assistente de código) foram utilizadas como apoio durante o desenvolvimento deste desafio para: estruturar o notebook com boas práticas contra *data leakage*, expandir os experimentos comparativos (*undersampling* vs. SMOTE e varredura de limiares), melhorar a visualização das métricas e redigir esta documentação. Todo o código foi **executado integralmente do início ao fim** e os números apresentados neste README foram extraídos diretamente das saídas salvas em [`deteccao_fraude_cartao.ipynb`](./deteccao_fraude_cartao.ipynb).

---

## 7. Estrutura do Repositório e Como Executar

```text
.
├── .gitignore
├── README.md
├── deteccao_fraude_cartao.ipynb   # Notebook completo com todas as saídas e gráficos salvos
└── requirements.txt               # Dependências Python
```

Para executar localmente:

```bash
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux/macOS:          source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook deteccao_fraude_cartao.ipynb
```
