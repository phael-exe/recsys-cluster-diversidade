# Clusterização e Diversidade em Recomendações (MovieLens 32M)

Projeto da disciplina **Aprendizado de Máquina Não Supervisionado (AMNS)** investigando como a clusterização de filmes a partir de padrões de preferência dos usuários afeta o equilíbrio entre relevância e diversidade em sistemas de recomendação na escala do **MovieLens 32M**.

## Protocolo Experimental (Dataset Preparado)

O pacote `ml32m_preparado_ee1cff3601a62ff7.zip` (gerado por `MovieLens32M.ipynb` na pasta compartilhada do Google Drive) define:

- **Divisão temporal global (UTC):**
  - `treino.parquet` (`< 2018-10-03T07:21:45Z`): 25.600.163 avaliações, 170.491 usuários, 50.977 filmes elegíveis.
  - `validacao.parquet` (`2018-10-03` a `2020-11-05`): 3.200.020 avaliações (473.059 elegíveis, 188.765 positivos com nota ≥ 4.0, 6.374 usuários com positivo).
  - `teste.parquet` (`≥ 2020-11-05T19:45:35Z`): 3.200.021 avaliações (308.792 elegíveis, 116.944 positivos, 4.275 usuários com positivo).
  - `catalogo.parquet`: 87.585 filmes (`50.977` com `elegivel == True`).
  - `auditoria.json`: estatísticas e validação de integridade (esparsidade global: 99,82%).
- **Regras de avaliação:**
  - Elegibilidade fixa no treino (`min_notas_usuario_treino = 5`, `min_notas_filme_treino = 1`, `nota_relevante = 4.0`).
  - Candidatos: todos os 50.977 filmes elegíveis, removendo itens já vistos pelo usuário no treino (para validação) ou treino + validação (para teste).

## Estrutura do Repositório

```text
├── configs/                 # Configurações do protocolo experimental
├── docs/                    # Guias e relatórios prontos para o grupo
├── notebooks/               # Notebooks enxutos para execução no Colab Pro
├── scripts/                 # CLIs de treinamento, clusterização e reordenação
├── src/recsys_ml32m/        # Pacote Python modular
│   ├── data.py              # Carga do pacote ZIP, mapeamento contíguo e modo piloto
│   ├── baselines.py         # Baselines (MostPopular, UserItemBias)
│   ├── models/              # Fatoração de Matrizes (PMF, BiasedMF, NMF, PureSVD, BPRMF, WeightedMF) + loader
│   ├── clustering/          # Fase 2: K-Means, NMF dominante, Spherical K-Means esparso, Louvain e inspeção
│   ├── reranking/           # Fase 3: Sem cluster, MMR-Cluster, SMMR-Cluster, Cotas e fronteira de Pareto
│   ├── presets.py           # Hiperparâmetros calibrados e tabela de justificativas
│   ├── evaluation/          # Métricas (MAE, RMSE, Precision/Recall/NDCG/ILD/Novelty@1..10, Cobertura, Entropia, Gini)
│   └── plots.py             # Gráficos comparativos e curvas de convergência
└── tests/                   # Testes unitários e de protocolo
```

Documentação para o grupo:
- Fase 1 (Treino MF): [docs/guia_fase1_treino_mf.md](docs/guia_fase1_treino_mf.md) e [docs/treinamento_att.md](docs/treinamento_att.md)
- Fases 2 e 3 (Clusterização & Diversidade v0): [docs/fase2_3_resultados_v0.md](docs/fase2_3_resultados_v0.md)

## Como rodar localmente (desenvolvimento e piloto)

```bash
uv sync --extra dev
uv run pytest
uv run python scripts/train_mf.py --zip-path data/ml32m_preparado_ee1cff3601a62ff7.zip --pilot-users 2000
```

## Como rodar no Google Colab Pro (base completa)

Abra `notebooks/01_treinamento_mf_colab.ipynb` no Colab Pro (GPU recomendada). Como o repositório é **privado**, cadastre um Personal Access Token (PAT com escopo `repo`) nos **Secrets do Colab** com o nome `GITHUB_TOKEN` (ícone de chave na barra lateral esquerda) antes de executar; o notebook clona o repositório, baixa `ml32m_preparado_ee1cff3601a62ff7.zip` da pasta compartilhada e salva os embeddings e métricas no seu Google Drive.

## Referências Metodológicas Principais

- Harper, F. M., & Konstan, J. A. (2015). *The MovieLens Datasets: History and Context*. ACM TiiS.
- Bobadilla, J., Dueñas-Lerín, J., Ortega, F., & Gutiérrez, A. (2024). *Comprehensive Evaluation of Matrix Factorization Models for Collaborative Filtering Recommender Systems*. IJIMAI / arXiv:2410.17644.
