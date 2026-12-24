Datathon — o desafio final de machine learning engineering
Tema Central: Plataforma Inteligente de Suporte Híbrido: Triagem, RAG e Observabilidade.
Contexto
O(a) aluno(a) construirá o motor de um "Copilot de Suporte" ponta a ponta: o sistema recebe um chamado técnico; primeiro, um modelo Clássico avalia a categoria do chamado e um framework de observabilidade detecta se os dados estão sofrendo Drift. Se for um problema técnico, a API aciona um sistema RAG que lê PDFs de manuais e gera a solução via LLM, passando por validações rígidas de segurança (Guardrails).

## Baseline de classificação

Treinar o baseline TF-IDF + Regressão Logística:

```powershell
.\\.venv\\Scripts\\python.exe training\\train_baseline.py
```

O comando gera:

- `models/tfidf_logistic_regression.joblib`: pipeline completo de inferência;
- `models/baseline_metrics.json`: acurácia global, F1 macro, F1 ponderado e métricas por categoria;
- `models/baseline_category_metrics.csv`: acurácia one-vs-rest, precisão, recall, F1 e suporte por categoria;
- `models/baseline_confusion_matrix.csv`: matriz de confusão no conjunto de teste.

Os dados são divididos de forma estratificada, usando 20% para teste e seed 42.