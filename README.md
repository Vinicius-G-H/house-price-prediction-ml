# House Prices — Previsão de preços de imóveis (Ames, Iowa)

Solução completa, de ponta a ponta, para a competição **House Prices: Advanced Regression Techniques** (Kaggle): prever o preço de venda (`SalePrice`) de imóveis residenciais de Ames, Iowa (EUA), a partir de 79 variáveis explicativas.

O projeto percorre todo o fluxo de ciência de dados em três notebooks executados e documentados — análise exploratória, pré-processamento e modelagem — com cada decisão justificada por evidência (inspeção dos dados, experimentos e validação cruzada), inclusive quando o resultado mostrou que uma ideia **não** ajudava.

**Resultado:** blend de **Regressão Lasso + XGBoost** com RMSE em escala log de **≈ 0,109** na validação cruzada (out-of-fold), contra ≈ 0,111 do melhor modelo individual.

---

## Métrica

O desempenho é medido pelo **RMSE entre o logaritmo do preço previsto e o do preço real**:

```
RMSE = sqrt( (1/n) · Σ ( log(ŷᵢ) − log(yᵢ) )² )
```

Assim, erros em casas caras e baratas têm o mesmo peso relativo. Por isso o alvo é treinado como `log1p(SalePrice)`, e o RMSE calculado diretamente sobre ele é a métrica oficial.

---

## Estrutura do repositório

```
.
├── eda.ipynb                       # 1. Análise exploratória de dados
├── preprocessamento_final.ipynb    # 2. Limpeza, ausentes, outliers, codificação ordinal
├── modelagem_final.ipynb           # 3. Comparação de modelos, blend e submissão
│
├── train.csv                       # dados de treino (com SalePrice)        ┐ baixados do Kaggle
├── test.csv                        # dados de teste (sem SalePrice)          │ (ver seção "Dados")
├── sample_submission.csv           # formato exigido para a submissão        │
├── data_description.txt            # dicionário de dados                     ┘
│
├── X_train_processado.csv          # gerado por preprocessamento_final.ipynb
├── X_test_processado.csv           # gerado por preprocessamento_final.ipynb
├── y_train_log.csv                 # gerado por preprocessamento_final.ipynb (alvo em log1p)
├── test_ids.csv                    # gerado por preprocessamento_final.ipynb
├── submission_final.csv            # gerado por modelagem_final.ipynb (previsão final)
│
├── requirements.txt
└── README.md
```

Os notebooks leem e gravam os arquivos no **diretório de trabalho**, então todos devem ser executados a partir da pasta que contém os CSVs.

---

## Pipeline

### 1. Análise exploratória — `eda.ipynb`

- Distribuição do alvo: assimetria 1,88 → 0,12 após `log1p`.
- Mapa completo de valores ausentes, com a **classificação lida do dicionário de dados** (ausência estrutural × dado genuinamente faltante).
- **Auditoria de consistência** dentro de grupos de colunas relacionadas e anomalias lógicas (anos, somas de áreas).
- Análise univariada, bivariada (numéricas e categóricas), matriz de correlação e multicolinearidade.
- Detecção de outliers (`GrLivArea` × `SalePrice`) e análise temporal.
- Síntese de insights que orientam o pré-processamento.

### 2. Pré-processamento — `preprocessamento_final.ipynb`

Transforma os dados brutos em uma matriz limpa, consistente e **sem vazamento de dados**:

- **Leitura correta dos CSVs:** `"None"` é uma categoria legítima (ex.: `MasVnrType`), não um dado ausente. A leitura padrão do `pandas` a converteria em `NaN`.
- Remoção de 2 outliers de `GrLivArea` e transformação logarítmica do alvo.
- Correção de tipos antes de qualquer codificação (`MSSubClass`, `MoSold`, `YrSold` são categorias).
- **Inconsistências dentro de grupos de colunas:** casas em que o dataset indica que um recurso existe, mas parte dos atributos está ausente ou contraditória. Tratadas **antes** do preenchimento genérico:

  | Grupo | Casos | Evidência de que o recurso existe |
  |---|---|---|
  | Garagem | 2 | `GarageType` preenchido, mas outros dados de garagem ausentes |
  | Porão | 9 | `TotalBsmtSF > 0`, mas coluna categórica do porão ausente |
  | Revestimento de alvenaria | 5 | `MasVnrArea` entre 198 e 344 pés², mas tipo `"None"`/ausente |
  | Piscina | 3 | `PoolArea > 0`, mas `PoolQC` ausente |
  | Recurso diverso | 1 | `MiscVal = 17.000`, mas `MiscFeature` ausente |
  | Ano da garagem | 1 | `GarageYrBlt = 2207` (erro de digitação, corrigido para 2007) |

- Preenchimento estrutural (`"None"`/`0`) apenas para as 14 variáveis que o dicionário define com nível `NA`.
- **Codificação ordinal** de 23 variáveis, respeitando a ordem semântica (`Po < Fa < TA < Gd < Ex` etc.); as 23 nominais seguem como texto para o one-hot na modelagem.
- **Imputação proporcional ao problema:** regra do dicionário (`Functional` → `"Typ"`) e moda do treino para os poucos casos categóricos isolados; **KNN** para `LotFrontage` (486 valores), **validado empiricamente** escondendo valores conhecidos:

  | Método | RMSE ao recuperar `LotFrontage` (pés) |
  |---|---|
  | **KNN (k=5)** | **16,87** |
  | Mediana do bairro | 19,63 |
  | Mediana global | 20,71 |

- Toda estatística aprendida (moda, `StandardScaler`, `KNNImputer`) é ajustada **somente com o treino**.
- Exportação dos dados processados com **verificação de releitura** (o arquivo relido é idêntico ao que está em memória).

### 3. Modelagem — `modelagem_final.ipynb`

- Engenharia de atributos (`TotalSF`, `HouseAge`, `RemodAge`, `TotalBath`, `TotalPorchSF`) e one-hot das nominais (255 colunas no total).
- Comparação de 7 modelos por validação cruzada repetida (5 dobras × 2 repetições).
- Blend dos melhores modelos com pesos validados de forma honesta.
- Ajuste fino de hiperparâmetros com verificação em dobras novas.
- Inspeção das previsões e salvaguarda contra extrapolação do modelo linear.
- Geração e validação da submissão contra o `sample_submission.csv`.

---

## Resultados

RMSE em escala log, validação cruzada 5 × 2 (média das 10 avaliações):

| Modelo | RMSE |
|---|---|
| **Lasso** | **0,11140** |
| ElasticNet | 0,11228 |
| Ridge | 0,11297 |
| XGBoost | 0,11432 |
| LightGBM | 0,11805 |
| Gradient Boosting | 0,12035 |
| Random Forest | 0,13569 |

**Blend Lasso (60%) + XGBoost (40%):** RMSE out-of-fold (5 dobras) de **0,10884**, contra 0,11203 do Lasso e 0,11491 do XGBoost na mesma régua.

**Por que essa dupla?** Lasso, Ridge e ElasticNet erram quase do mesmo jeito (correlação dos erros ≈ 0,99), assim como os modelos de árvore entre si (≈ 0,92–0,95). Entre as duas famílias a correlação cai para ≈ 0,82–0,84, e é aí que o blend ganha.

### Testado e descartado (sem ganho nas validações)

| Ideia | Resultado |
|---|---|
| Adicionar mais modelos ao blend (Ridge, ElasticNet, LightGBM, Gradient Boosting) | Sem melhora na estimativa honesta (0,10889 com Lasso + XGBoost; 0,10892 com mais modelos) |
| `log1p` nas 37 variáveis numéricas assimétricas | Diferença desprezível (Lasso 0,11140 → 0,11149) |
| Remover variáveis colineares | Não melhora (Lasso 0,11140 → 0,11144) |
| Ajustar o `alpha` do Lasso por CV (`LassoCV`) | Mesmo erro do `alpha` fixo (0,11139 vs 0,11140) |
| Ajuste fino do XGBoost (`RandomizedSearchCV`) | Parecia melhor na busca, mas **não se confirmou em dobras novas** (0,11353 vs 0,11317 do original) |

### Salvaguarda contra extrapolação

Uma casa do teste (Id 2550) está acima da faixa do treino em nove variáveis de área ao mesmo tempo, e o Lasso extrapolava a previsão para ≈ US$ 1,7 milhão. As variáveis passaram a ser limitadas à faixa observada no treino (aprendida só no treino, dentro do `Pipeline`): neutro na validação cruzada (0,11140 → 0,11141), e a previsão do blend para essa casa cai de US$ 1,17 mi para US$ 839 mil.

---

## Como executar

**Pré-requisitos:** Python 3.11 ou superior (exigência do pandas 3). Testado com Python 3.12, pandas 3.0, NumPy 2.5, scikit-learn 1.9, XGBoost 3.4 e LightGBM 4.7.

```bash
# clonar o repositório
git clone <url-do-seu-repositorio>
cd <nome-do-repositorio>

# (recomendado) ambiente virtual
python3 -m venv venv
source venv/bin/activate          # Linux/Mac
venv\Scripts\activate             # Windows

# dependências
pip install -r requirements.txt
```

Execute os notebooks **na ordem** a partir da pasta do projeto (o segundo gera os arquivos que o terceiro consome):

```bash
jupyter notebook eda.ipynb                       # independente; só análise
jupyter notebook preprocessamento_final.ipynb    # gera X_*_processado, y_train_log e test_ids
jupyter notebook modelagem_final.ipynb           # gera submission_final.csv
```

A EDA e o pré-processamento rodam em segundos; a modelagem leva alguns minutos (cerca de 3 a 5 minutos em uma máquina de 1 núcleo, menos com mais núcleos).

Formato do arquivo final:

```
Id,SalePrice
1461,120951.16
1462,154777.92
1463,179393.03
...
```

### Atenção ao ler os arquivos processados

Ao consumir `X_train_processado.csv` e `X_test_processado.csv` fora dos notebooks, use esta receita de leitura:

```python
LEITURA_PROCESSADOS = dict(
    keep_default_na=False, na_values=[''],                          # "None" continua sendo texto
    dtype={'MSSubClass': str, 'MoSold': str, 'YrSold': str},        # categorias codificadas como número
)
X_train = pd.read_csv('X_train_processado.csv', **LEITURA_PROCESSADOS)
```

A leitura padrão do `pandas` converteria a categoria `"None"` (ex.: `GarageType`, `MasVnrType`, `MiscFeature`) em `NaN` e reinterpretaria as três colunas acima como inteiros.

---

## Principais decisões metodológicas

- **Sem vazamento de dados:** toda estatística aprendida (moda, padronização, KNN, faixa de limitação das variáveis) vem apenas do treino; na validação cruzada o ajuste ocorre dentro de cada dobra, via `Pipeline`.
- **Ausência estrutural × dado perdido:** nem todo `NaN` significa "o recurso não existe". O projeto detecta os casos em que o próprio dataset contradiz essa suposição.
- **Ordinal × nominal:** variáveis de qualidade respeitam a ordem semântica; variáveis sem ordem natural (bairro, por exemplo) usam one-hot, sem criar distâncias artificiais.
- **Validação honesta:** comparação de modelos por validação cruzada repetida, pesos do blend validados em partes separadas das previsões out-of-fold e hiperparâmetros conferidos em dobras que a busca nunca viu.
- **Resultados negativos reportados:** ideias que não trouxeram ganho foram testadas, documentadas e descartadas.

---

## Limitações

- O RMSE reportado é uma **estimativa por validação cruzada**; o score no conjunto de teste oficial pode diferir.
- Casas muito fora da faixa do treino (como o Id 2550) têm previsão de **incerteza elevada**, pois não há dados nessa região para sustentar nenhum modelo.
- O KNN de `LotFrontage` foi validado contra medianas simples; um modelo supervisionado (`HistGradientBoosting`) teve erro menor num teste exploratório (≈ 14,4 contra 16,9 pés) e é uma alternativa possível.

---

## Dados

Os dados são os da competição **House Prices: Advanced Regression Techniques** do Kaggle, baseados no *Ames Housing dataset* (Dean De Cock, 2011): 1.460 casas de treino e 1.459 de teste, com 79 variáveis explicativas que descrevem área, qualidade, ano de construção, localização, garagem, porão, entre outros aspectos. Baixe `train.csv`, `test.csv`, `sample_submission.csv` e `data_description.txt` na página da competição e coloque-os na pasta do projeto (caso não estejam versionados no repositório).

## Tecnologias

Python · pandas · NumPy · SciPy · scikit-learn · XGBoost · LightGBM · matplotlib · seaborn · Jupyter

## Autor

<!-- Adicione aqui seu nome e links (GitHub, LinkedIn). -->

## Licença

<!-- Defina a licença do repositório (por exemplo, MIT). -->
