Datathon — o desafio final de machine learning engineering
Tema Central: Plataforma Inteligente de Suporte Híbrido: Triagem, RAG e Observabilidade.
Contexto
O(a) aluno(a) construirá o motor de um "Copilot de Suporte" ponta a ponta: o sistema recebe um chamado técnico; primeiro, um modelo Clássico avalia a categoria do chamado e um framework de observabilidade detecta se os dados estão sofrendo Drift. Se for um problema técnico, a API aciona um sistema RAG que lê PDFs de manuais e gera a solução via LLM, passando por validações rígidas de segurança (Guardrails).

## MLflow

O treinamento registra cada execução no experimento
`support-ticket-classification`, incluindo hiperparâmetros, acurácia, F1 macro,
F1 ponderado, pipeline treinado e relatórios CSV/JSON. Por padrão, o tracking
local usa `mlflow.db` e salva os artefatos em `mlartifacts/` na raiz do projeto.

Instale as dependências e treine o baseline:

```powershell
poetry install --no-root
poetry run python training\train_baseline.py
```

O arquivo de dados esperado é
`data/processed/support_tickets_classification.csv` e não é versionado no
repositório. Para consultar as execuções locais:

```powershell
poetry run mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

A interface fica em `http://127.0.0.1:5000`. O destino do tracking e o nome do
experimento podem ser definidos pelas variáveis `MLFLOW_TRACKING_URI` e
`MLFLOW_EXPERIMENT_NAME`.

## Docker

O Docker Compose inicia a API e o servidor MLflow local. Os dados do MLflow
persistem no volume `mlflow_data`, e o modelo em `models/` é montado somente
para leitura pela API:

```powershell
docker compose up --build -d
```

A API fica em `http://127.0.0.1:8000` e o MLflow em
`http://127.0.0.1:5000`. Para executar o treinamento em container, com o
dataset local montado em modo somente leitura e os artefatos de modelo gravados
em `models/`:

```powershell
docker compose --profile training run --rm trainer
docker compose restart api
```

O serviço de treinamento envia as execuções ao MLflow do Compose. O serviço
`trainer` requer que o dataset esperado esteja presente na pasta local `data/`.
Para executar apenas a API sem Compose:

```powershell
docker build -t fiap-datathon-api .
docker run --rm -p 8000:8000 fiap-datathon-api
```

## Baseline de classificação

Treinar o baseline TF-IDF + Regressão Logística:

```powershell
.\.venv\Scripts\python.exe training\train_baseline.py
```

O comando gera:

- `models/tfidf_logistic_regression.joblib`: pipeline completo de inferência;
- `models/baseline_metrics.json`: acurácia global, F1 macro, F1 ponderado e métricas por categoria;
- `models/baseline_category_metrics.csv`: acurácia one-vs-rest, precisão, recall, F1 e suporte por categoria;
- `models/baseline_confusion_matrix.csv`: matriz de confusão no conjunto de teste.

Os dados são divididos de forma estratificada, usando 20% para teste e seed 42.

## API de classificação

Instale as dependências com `poetry install --no-root` e, a partir da raiz do
projeto, inicie a API:

```powershell
poetry run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

O arquivo do modelo deve existir em `models/tfidf_logistic_regression.joblib`;
caso contrário, execute primeiro o treinamento. A API falha na inicialização
se não conseguir carregar o modelo.

Envie um chamado com até 1000 caracteres para `POST /predict`:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post `
    -ContentType 'application/json' `
    -Body '{"ticket":"The router does not connect to the internet."}'
```

A resposta contém `category` e `confidence`, obtidas do modelo treinado.
Entradas ausentes, vazias ou inválidas recebem HTTP 422. A documentação
interativa está disponível em `http://127.0.0.1:8000/docs`.
O dataset utilizado no treino contém chamados em inglês; a qualidade em português
não foi avaliada. A confiança é a probabilidade do modelo, não uma garantia de
acerto.

Para executar os testes:

```powershell
poetry run python -m unittest discover -s tests -v
```