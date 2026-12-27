# Datathon — Plataforma Inteligente de Suporte Híbrido

Este projeto de Machine Learning Engineering desenvolve uma plataforma para
triagem e suporte a chamados técnicos. A solução combina classificação de texto
com aprendizado de máquina, uma API REST e rastreamento de experimentos,
com o objetivo de integrar também respostas fundamentadas em documentação,
observabilidade e governança de dados.

Atualmente, o projeto oferece um modelo de classificação TF-IDF e Regressão
Logística, uma API com validação de entrada, rastreamento com MLflow e execução
local com Docker. A arquitetura para implantação na AWS está documentada como
proposta teórica.

As próximas etapas incluem um pipeline RAG para consultar manuais em PDF e gerar
respostas fundamentadas e guardrails para entradas e saídas. O monitor de data
drift e utilitários iniciais de minimização de dados estão implementados para
execução local; eles não constituem, por si só, conformidade com a LGPD.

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

### Validação das requisições

O corpo de `POST /predict` deve ser um objeto JSON com o campo obrigatório
`ticket` do tipo texto. O texto original deve ter de 1 a 1000 caracteres,
incluindo espaços; valores compostos apenas por espaços são rejeitados.
Espaços nas extremidades são removidos antes da inferência. Valores de outros
tipos não são convertidos automaticamente.

Erros de validação retornam HTTP 422 com `detail`, uma lista contendo o tipo,
a localização e uma mensagem em português, sem repetir o valor enviado:

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "ticket"],
      "msg": "Campo obrigatório ausente."
    }
  ]
}
```

JSON malformado também recebe HTTP 422. Essa resposta não substitui cuidados
com logs de requisições e outros componentes da infraestrutura.

Para executar os testes:

```powershell
poetry run python -m unittest discover -s tests -v
```

## Observabilidade de drift e privacidade

O monitor usa o dataset processado local (`ticket` e `category`), cria uma
referência e uma amostra de produção simulada com divisão estratificada e seed
42, e gera um relatório Evidently. A simulação aumenta os comprimentos
característicos dos chamados; não representa dados reais de produção nem prova
drift operacional.

```powershell
poetry run python scripts\drift_report.py
```

O HTML fica em `reports/drift/data_drift.html` e o resumo reproduzível, sem
conteúdo dos chamados, em `reports/drift/summary.json`. O relatório recebe
somente categoria e contagens derivadas de texto — nunca o texto original.
Altere `--data-path`, `--report-path`, `--summary-path` e `--random-state` para
outras entradas e destinos locais.

`app/privacy.py` oferece mascaramento auxiliar de e-mails, CPFs e telefones
brasileiros reconhecidos por padrões. Ele não identifica nomes nem todos os
formatos possíveis e não é detector completo de dados pessoais. Use-o como
defesa em profundidade antes de qualquer compartilhamento externo, junto de
revisão dos dados, base legal, controle de acesso e avaliação do fornecedor.
Atualmente a API classifica localmente e não chama LLMs ou outros serviços
externos; não envie dados pessoais reais para testes.

Para produção, defina e aplique prazos de retenção, restrinja acesso aos dados
brutos, desative a gravação dos corpos das requisições e mantenha logs sem texto
de chamados ou identificadores. O script de drift não armazena chamados,
payloads rejeitados ou identificadores.

## Arquitetura cloud proposta — AWS

Esta arquitetura é **teórica**: não há deploy, recursos AWS ou integração S3
implementados neste repositório. Ela contempla a API de classificação existente.
O relatório de drift é executado localmente; monitoramento contínuo e RAG ainda
não estão implantados.

```text
Cliente HTTPS -> API Gateway -> balanceador interno -> ECS Fargate (API)
                                                        |
                                      modelo versionado no S3 ou na imagem
Treinamento isolado -> MLflow -> banco gerenciado + artefatos no S3
```

- **Containers e API:** publicar a imagem no Amazon ECR e executar tarefas ECS
  Fargate em sub-redes privadas. O API Gateway expõe HTTPS, aplica autenticação,
  autorização e limites de requisição e encaminha ao Application Load Balancer
  interno por integração privada. Restringir security groups ao tráfego necessário.
- **Escalabilidade:** configurar Application Auto Scaling para ajustar o número
  de tarefas por CPU, memória ou carga, com limites mínimo e máximo. Distribuir
  tarefas entre zonas de disponibilidade. Implementar um endpoint de saúde
  dedicado antes de configurar os health checks; ele ainda não existe na API.
- **Modelo e artefatos:** versionar o modelo no S3 e disponibilizá-lo no caminho
  esperado pela API antes da inicialização, ou incorporá-lo à imagem versionada.
  A versão do modelo deve corresponder às dependências da imagem. O MLflow pode
  armazenar artefatos no S3 e usar um banco gerenciado, como Amazon RDS para
  PostgreSQL, em vez do SQLite local. Essas integrações ainda exigem configuração
  e implementação; o volume e o SQLite do Compose são apenas para uso local.
- **Configuração e segredos:** usar variáveis de ambiente para configurações não
  sensíveis e AWS Secrets Manager ou Systems Manager Parameter Store para segredos.
  Conceder acesso por IAM roles específicas para cada serviço, sem chaves fixas.
- **Logs e monitoramento:** encaminhar logs dos containers ao CloudWatch Logs e
  criar métricas e alarmes para erros HTTP, latência, disponibilidade e recursos.
  Evitar registrar texto dos chamados, credenciais e dados pessoais; aplicar
  controle de acesso e retenção aos logs.
- **Segurança:** usar TLS, criptografia em repouso para S3 e banco de dados,
  políticas IAM de menor privilégio, acesso privado aos serviços e backups
  testados. Manter o MLflow restrito à rede autorizada e proteger o acesso à API;
  revisar imagens, dependências e políticas antes de qualquer implantação.