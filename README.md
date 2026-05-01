# Cancer Detection API

**Predição de Tumores de Mama via API REST**

Sistema de Machine Learning que classifica tumores de mama como **malignos** ou **benignos** com base em características extraídas de imagens de biópsia por agulha fina (FNA — Fine Needle Aspiration).

---

## Sobre o Projeto

| Item | Detalhe |
|---|---|
| **Dataset** | Wisconsin Breast Cancer Dataset (sklearn) |
| **Tipo de tarefa** | Classificação binária supervisionada |
| **Modelo** | Random Forest + StandardScaler (Pipeline) |
| **Modalidade de produção** | API para predição online (FastAPI) |
| **Containerização** | Docker + docker-compose |

### Métricas do Modelo (conjunto de teste)

| Métrica | Valor |
|---|---|
| Acurácia | ~97% |
| ROC-AUC | ~99% |
| Precisão (Maligno) | ~97% |
| Recall (Maligno) | ~96% |

---

## Pré-requisitos

- [Docker](https://docs.docker.com/get-docker/) e [Docker Compose](https://docs.docker.com/compose/)
- [Python 3.10+](https://www.python.org/) e [Jupyter](https://jupyter.org/) — apenas para executar o notebook

---

## Estrutura do Repositório

```
projeto/
├── notebook/
│   └── breast_cancer_analysis.ipynb   # Análise, treinamento e serialização do modelo
├── api/
│   ├── app/
│   │   ├── main.py       # Endpoints FastAPI
│   │   ├── model.py      # Carregamento e inferência
│   │   └── schemas.py    # Modelos Pydantic (entrada/saída)
│   ├── Dockerfile
│   └── requirements.txt
├── models/
│   └── model.pkl         # Gerado pelo notebook (não versionado)
├── docker-compose.yml
└── README.md
```

---

## Passo 1 — Gerar o Modelo

Antes de subir a API, é necessário executar o notebook para treinar e serializar o modelo.

```bash
# Instale as dependências do notebook
pip install numpy pandas matplotlib seaborn scikit-learn jupyter

# Execute o notebook (a partir da raiz do projeto)
jupyter nbconvert --to notebook --execute notebook/breast_cancer_analysis.ipynb
```

Após a execução, o arquivo `models/model.pkl` será criado automaticamente.

> **Alternativa:** Abra o notebook no Jupyter Lab/Notebook e execute todas as células (`Kernel → Restart & Run All`).

---

## Passo 2 — Subir a API com Docker

```bash
# A partir da raiz do projeto
docker-compose up --build
```

A API estará disponível em `http://localhost:8000`.

Para parar:

```bash
docker-compose down
```

---

## Endpoints

### `GET /`

Verifica se o serviço está online.

**Resposta:**
```json
{
  "status": "online",
  "service": "Cancer Detection API",
  "version": "1.0.0"
}
```

---

### `GET /health`

Verifica se o modelo foi carregado corretamente.

**Resposta (saudável):**
```json
{ "status": "healthy", "model_loaded": true }
```

**Resposta (falha):** HTTP 503

---

### `GET /model/info`

Retorna metadados do modelo em produção.

**Resposta:**
```json
{
  "model_type": "RandomForestClassifier",
  "feature_count": 30,
  "classes": ["malignant", "benign"],
  "metrics": {
    "roc_auc": 0.9971,
    "accuracy": 0.9737
  },
  "status": "loaded"
}
```

---

### `POST /predict`

Realiza a predição para **um único tumor**.

**Entrada (JSON):**

Todas as 30 features são obrigatórias, positivas e em ponto flutuante.

| Campo | Tipo | Descrição | Exemplo |
|---|---|---|---|
| `mean_radius` | float | Raio médio do tumor (mm) | 14.5 |
| `mean_texture` | float | Textura média | 19.3 |
| `mean_perimeter` | float | Perímetro médio (mm) | 92.0 |
| `mean_area` | float | Área média (mm²) | 654.0 |
| `mean_smoothness` | float | Suavidade média | 0.096 |
| `mean_compactness` | float | Compacidade média | 0.107 |
| `mean_concavity` | float | Concavidade média | 0.091 |
| `mean_concave_points` | float | Pontos côncavos médios | 0.048 |
| `mean_symmetry` | float | Simetria média | 0.181 |
| `mean_fractal_dimension` | float | Dimensão fractal média | 0.063 |
| `radius_error` | float | Erro do raio | 0.432 |
| `texture_error` | float | Erro de textura | 1.05 |
| `perimeter_error` | float | Erro do perímetro | 2.97 |
| `area_error` | float | Erro da área | 28.6 |
| `smoothness_error` | float | Erro de suavidade | 0.006 |
| `compactness_error` | float | Erro de compacidade | 0.016 |
| `concavity_error` | float | Erro de concavidade | 0.021 |
| `concave_points_error` | float | Erro de pontos côncavos | 0.009 |
| `symmetry_error` | float | Erro de simetria | 0.019 |
| `fractal_dimension_error` | float | Erro de dimensão fractal | 0.003 |
| `worst_radius` | float | Pior raio | 16.6 |
| `worst_texture` | float | Pior textura | 25.5 |
| `worst_perimeter` | float | Pior perímetro (mm) | 107.3 |
| `worst_area` | float | Pior área (mm²) | 880.6 |
| `worst_smoothness` | float | Pior suavidade | 0.132 |
| `worst_compactness` | float | Pior compacidade | 0.255 |
| `worst_concavity` | float | Pior concavidade | 0.277 |
| `worst_concave_points` | float | Piores pontos côncavos | 0.115 |
| `worst_symmetry` | float | Pior simetria | 0.289 |
| `worst_fractal_dimension` | float | Pior dimensão fractal | 0.083 |

**Exemplo de requisição:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "mean_radius": 14.5, "mean_texture": 19.3, "mean_perimeter": 92.0,
    "mean_area": 654.0, "mean_smoothness": 0.096, "mean_compactness": 0.107,
    "mean_concavity": 0.091, "mean_concave_points": 0.048,
    "mean_symmetry": 0.181, "mean_fractal_dimension": 0.063,
    "radius_error": 0.432, "texture_error": 1.05, "perimeter_error": 2.97,
    "area_error": 28.6, "smoothness_error": 0.006, "compactness_error": 0.016,
    "concavity_error": 0.021, "concave_points_error": 0.009,
    "symmetry_error": 0.019, "fractal_dimension_error": 0.003,
    "worst_radius": 16.6, "worst_texture": 25.5, "worst_perimeter": 107.3,
    "worst_area": 880.6, "worst_smoothness": 0.132, "worst_compactness": 0.255,
    "worst_concavity": 0.277, "worst_concave_points": 0.115,
    "worst_symmetry": 0.289, "worst_fractal_dimension": 0.083
  }'
```

**Saída:**
```json
{
  "prediction": 1,
  "label": "benign",
  "probability_malignant": 0.04,
  "probability_benign": 0.96,
  "confidence": "Alta"
}
```

| Campo | Tipo | Descrição |
|---|---|---|
| `prediction` | int | `0` = Maligno, `1` = Benigno |
| `label` | string | `"malignant"` ou `"benign"` |
| `probability_malignant` | float | Probabilidade do tumor ser maligno (0–1) |
| `probability_benign` | float | Probabilidade do tumor ser benigno (0–1) |
| `confidence` | string | `"Alta"` (≥85%), `"Média"` (≥65%), `"Baixa"` (<65%) |

---

### `POST /predict/batch`

Realiza predições para **múltiplos tumores** em uma única requisição (máximo 100).

**Entrada:** lista de objetos com a mesma estrutura do `/predict`.

**Exemplo:**
```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '[{...amostra1...}, {...amostra2...}]'
```

**Saída:**
```json
{
  "count": 2,
  "predictions": [
    { "prediction": 1, "label": "benign", "probability_malignant": 0.04, ... },
    { "prediction": 0, "label": "malignant", "probability_malignant": 0.93, ... }
  ]
}
```

---

## Documentação Interativa

Com a API rodando, acesse:

- **Swagger UI:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

Nelas é possível testar todos os endpoints diretamente pelo navegador, sem necessidade de ferramentas externas.

---

## Sobre o Dataset

O **Wisconsin Breast Cancer Dataset** contém 569 amostras de tumores de mama, com 30 características numéricas extraídas de imagens digitalizadas de punção aspirativa por agulha fina (FNA). Cada feature descreve propriedades do núcleo celular (raio, textura, perímetro, área, suavidade, compacidade, concavidade, simetria e dimensão fractal), calculadas como média, erro padrão e pior valor.

- 357 tumores benignos (63%)
- 212 tumores malignos (37%)

> Este projeto tem fins **exclusivamente educacionais** e não deve ser utilizado para diagnóstico médico real.
