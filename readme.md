# Prova – Regressão Logística (Voice Gender)
### Integrantes:
- **Vitor Pinheiro Nascimento – RM553693**  
- **Matheus Farias de Lima – RM554254**  
- **Miguel Parrado – RM554007**  
- **Gabriel Leão – RM552642**

---

## 🎯 Objetivo do Projeto
O objetivo foi desenvolver um modelo de **Regressão Logística** capaz de classificar vozes entre **masculinas** e **femininas** com base em medidas acústicas.  
O trabalho incluiu a **análise exploratória dos dados**, **padronização das variáveis**, **busca de hiperparâmetros com validação cruzada (GridSearchCV)** e, por fim, um **experimento com RMSE** para comparar funções de perda.

O dataset utilizado foi o **“Gender Recognition by Voice and Speech Analysis”**, contendo 3.168 amostras e 21 variáveis (20 numéricas e 1 categórica).  
A variável alvo (`label`) representa o gênero da voz — 50% `male` e 50% `female`.

---

## 🧩 Parte A – Análise Exploratória e Modelagem

### 1️⃣ Preparação e Pré-processamento
- O arquivo `voice.csv` foi carregado localmente no Colab.  
- O campo `label` foi convertido para valores binários:  
  `male → 0` e `female → 1`.  
- A divisão dos dados foi feita em **80% para treino** e **20% para teste**, com **estratificação**, garantindo o balanceamento entre as classes.

📌 **Resumo do dataset:**
- Linhas: 3.168  
- Colunas: 21  
- Tipo de dados: 20 variáveis numéricas (`float64`) e 1 categórica (`label`)  
- Balanceamento: 50% vozes masculinas e 50% femininas  

---

### 2️⃣ Análise Exploratória (EDA)
Foram analisadas estatísticas descritivas, histogramas e a matriz de correlação.

**Principais observações:**
- As features possuem **amplitudes bem diferentes**, o que justificou a **padronização com StandardScaler**.  
- Algumas variáveis mostraram **distribuições assimétricas e outliers**, comuns em dados de voz.  
- A matriz de correlação revelou **alta correlação entre algumas variáveis**, sugerindo **multicolinearidade**.

💬 **Conclusão da EDA:**  
A padronização e o uso de regularização (L1/L2) eram necessários para evitar distorções e garantir que todas as variáveis tivessem o mesmo peso na regressão logística.

---

### 3️⃣ Padronização e Busca de Hiperparâmetros (GridSearchCV)
Foi aplicado o `StandardScaler()` seguido de um `LogisticRegression()` testando combinações de penalização e intensidade de regularização com validação cruzada de 5 folds.

**Parâmetros testados:**
- Penalização: `L1` e `L2`
- Valores de `C`: `[0.01, 0.1, 1, 10, 100]`
- Solver: `liblinear`

**🔹 Resultados:**
- **Melhores parâmetros:** `{'penalty': 'l1', 'C': 0.1}`  
- **Melhor acurácia média (validação cruzada):** **0.9743**

💬 **Interpretação:**  
O modelo com **L1 (Lasso)** obteve o melhor resultado, indicando que a regularização mais forte (C menor) foi mais eficiente.  
O L1 também ajuda a eliminar variáveis menos importantes, tornando o modelo mais simples e interpretável.

---

### 4️⃣ Modelo Final e Avaliação
Após identificar os melhores hiperparâmetros, o modelo foi reajustado no conjunto de treino e avaliado no conjunto de teste.

**📊 Resultados no teste:**
- **Acurácia:** 0.9637  
- **Precisão média:** 0.96  
- **Recall médio:** 0.96  
- **F1-score:** 0.96  

**Matriz de Confusão:**

|            | Previsto: 0 | Previsto: 1 |
|-------------|-------------|-------------|
| **Real: 0** | 307         | 10          |
| **Real: 1** | 13          | 304         |

💬 **Interpretação:**  
O modelo final apresentou **excelente desempenho e equilíbrio entre as classes**.  
As métricas foram praticamente iguais para ambos os gêneros, mostrando que o modelo não favoreceu nenhuma categoria.  
A regularização L1 manteve o desempenho alto e reduziu o impacto de variáveis redundantes.

---

### 5️⃣ Comparação entre L1 (Lasso) e L2 (Ridge)

| Feature    | Coef_L1 | Coef_L2 |
|-------------|----------|----------|
| meanfun     | 4.6707  | 3.6385  |
| skew        | 0.6499  | 0.3319  |
| sfm         | 0.3429  | 0.7760  |
| modindx     | 0.1617  | 0.2939  |
| Q25         | 0.0000  | 0.6353  |
| median      | 0.0000  | 0.1918  |
| sd          | 0.0000  | -0.0917 |
| meanfreq    | 0.0000  | -0.0704 |
| mode        | 0.0000  | -0.0699 |
| centroid    | 0.0000  | -0.0704 |

💬 **Análise:**  
O **Lasso (L1)** zera coeficientes de variáveis menos relevantes, criando um modelo mais simples e interpretável.  
O **Ridge (L2)**, por outro lado, mantém todos os coeficientes pequenos, sendo mais estável em presença de multicolinearidade.

**Conclusão dessa etapa:**  
O modelo L1 foi o mais adequado, pois conseguiu selecionar as variáveis mais significativas e manteve alto desempenho.

---

## 🧮 Parte B – Teste com RMSE (Função de Perda Alternativa)

Foi testada uma variação experimental da regressão logística substituindo a função de perda padrão (log-loss) pelo **RMSE (Root Mean Squared Error)**, apenas para comparação.

**Resultados obtidos:**
- **RMSE:** 0.1698  
- **AUC:** 0.9886  

💬 **Interpretação:**
- O RMSE baixo indica previsões próximas aos valores reais, mas não representa bem a confiabilidade das probabilidades.  
- O AUC próximo de 1 mostra que o modelo separa muito bem as classes.  
- A curva ROC ficou bem próxima do canto superior esquerdo, evidenciando alto desempenho.

**Conclusão da Parte B:**  
Apesar de o RMSE ter apresentado bons valores, ele **não é apropriado** para regressão logística, pois não penaliza adequadamente previsões muito erradas.  
A **log-loss** continua sendo a melhor função de perda, por manter as probabilidades bem calibradas e coerentes.

---

## 🧠 Conclusão Final
A regressão logística alcançou **excelente desempenho** na classificação de vozes masculinas e femininas.  
O modelo com **penalização L1 e C = 0.1** se destacou, evitando overfitting e simplificando a interpretação.  
O teste com RMSE comprovou que, embora o modelo continue performando bem, ele perde em calibração probabilística.  
Dessa forma, a **log-loss é a função mais adequada** para esse tipo de problema, garantindo resultados consistentes e interpretáveis.

---

## 📂 Estrutura final do projeto
