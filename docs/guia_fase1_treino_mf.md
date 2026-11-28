# Guia da Fase 1 — Treinamento do Recomendador (`01_treinamento_mf_colab.ipynb`)

Resumo estruturado para compartilhar com o grupo explicando **cada parte do notebook de treinamento**, **todos os hiperparâmetros usados**, **por que cada ajuste foi feito** e **o que essa etapa entrega para as Fases 2 e 3**.

---

## Visão Geral da Fase 1

Nesta etapa treinamos os recomendadores base por **Fatoração de Matrizes (MF)** sobre o pacote temporal oficial (`ml32m_preparado_ee1cff3601a62ff7.zip`: `25.600.163` notas de treino, `170.491` usuários, `50.977` filmes elegíveis).

Seguimos dois objetivos complementares do planejamento:
1. **Predição de notas (`MAE`/`RMSE`)** seguindo *Bobadilla et al. (2024, arXiv:2410.17644)*: `PMF`, `BiasedMF` e `NMF`.
2. **Ranking Top-10 em todo o catálogo (`50.977` filmes)** para servir de base ao re-ranking com diversidade: `PureSVD` (*TruncatedSVD*), `BPRMF` e `WeightedMF`, comparados aos baselines `MostPopular` e `UserItemBias`.

---

## Descrição Parte a Parte do Notebook

### Parte 1 — Configuração do Experimento
- Define o repositório privado no GitHub (`recsys-cluster-diversidade`), o ID da pasta compartilhada no Drive (`1FfpLWylCAgML0z1XDNl6NrneCK6njvBg`), `BATCH_SIZE=131072` e a flag `PILOTO` (`False` para base completa).
- Mantém `USAR_PRESETS_CALIBRADOS = True` para aplicar os hiperparâmetros específicos otimizados por família de modelo, e deixa `AVALIAR_TESTE = False` para não vazar decisões no conjunto de teste antes do congelamento final.

### Parte 2 — Ambiente (Colab Pro L4 + High-RAM), GitHub e Dados
- Confere a GPU CUDA disponível, monta o Google Drive pessoal (`/content/drive`) para salvar resultados de forma persistente e clona o repositório usando o secret `GITHUB_TOKEN`.
- Instala o pacote local com `pip install --no-deps -e` (sem mexer no PyTorch/CUDA do Colab) e baixa `ml32m_preparado_ee1cff3601a62ff7.zip` direto da pasta compartilhada para o disco da sessão.

### Parte 3 — Carga do Protocolo Temporal e Registro de Hiperparâmetros
- Carrega os Parquets respeitando estritamente o protocolo:
  - Treino usa apenas interações `< 2018-10-03`.
  - Validação (`6.374` usuários com positivo `rating >= 4.0`) mascara os filmes vistos no **treino**.
  - Teste (`4.275` usuários com positivo) mascara os filmes vistos no **treino + validação**.
- Gera a tabela `hiperparametros_justificativas.csv` documentando todas as escolhas experimentais.

### Parte 4 — Treinamento dos 2 Baselines e 6 Modelos MF
Treina e salva os embeddings (`P.npy` de usuários e `Q.npy` de filmes) após cada modelo:
- `most_popular`: baseline não personalizado por contagem de positivos (`rating >= 4.0`).
- `bias_baseline`: preditor linear regularizado $\mu + b_u + b_i$.
- `pmf` (*Probabilistic MF*): fatoração latente centrada na média global ($\mu + p_u \cdot q_i$).
- `biased_mf`: fatoração com vieses de usuário e item ($\mu + b_u + b_i + p_u \cdot q_i$) — referência principal em `MAE`/`RMSE`.
- `nmf` (*Non-Negative MF*): impõe $P \ge 0, Q \ge 0$ por gradiente projetado, gerando fatores interpretáveis e agrupáveis pelo fator dominante na Fase 2.
- `pure_svd` (*TruncatedSVD*): decomposição espectral sobre a matriz esparsa ponderada dos positivos (`rating - 3.0` para notas $\ge 4.0$), alinhada diretamente ao uso de *Truncated SVD* previsto no planejamento inicial.
- `bpr_mf` (*Bayesian Personalized Ranking*): otimização par-a-par para ordenação Top-N com amostragem de múltiplos negativos por positivo.
- `weighted_mf`: MSE implícito (`1` para positivos vs. `0` para negativos amostrados com peso calibrado), gerando boa combinação entre relevância e cobertura de catálogo.

### Parte 5 — Avaliação `N = 1..10`, Convergência e Gráficos
- Gera `convergencia_validacao.png` (evolução de `val_mae` e `val_ndcg@10` por época para checar ausência de overfitting).
- Gera `curvas_validacao_mf.png` com as 5 curvas para `N = 1..10` (`Precision@N`, `Recall@N`, `NDCG@N`, `ILD_genre@N` e `Novelty@N`), além de `Coverage@10`, `Entropy@10` e `Gini@10` na tabela resumida.

### Parte 6 — Teste Congelado (Opcional) e Saídas para as Fases 2 e 3
- Mantém o teste bloqueado até a definição final do pipeline completo.
- Entrega no Drive (`MyDrive/recsys_cluster_diversidade/resultados_ml32m_v2/models/<modelo>/`) os arquivos `Q.npy`, `P.npy`, `b_u.npy`, `b_i.npy`, `movie_ids.npy` e `user_ids.npy` prontos para:
  - **Fase 2:** clusterização dos `50.977` filmes (`K-Means`/`MiniBatchKMeans` sobre `Q.npy`, fator dominante do `NMF`, `Spherical K-Means` e `Louvain`) + inspeção de tamanhos e gêneros por grupo.
  - **Fase 3:** reordenação com diversidade (`MMR` / `SMMR` e cotas por cluster) e avaliação final no teste congelado.

---

## Tabela de Hiperparâmetros e Evolução v1 → v2 (Validada no Piloto de 2.000 Usuários)

| Parâmetro | v1 (inicial) | v2 (calibrado) | Motivo da alteração (evidência no piloto) |
| :--- | :---: | :---: | :--- |
| `ReduceLROnPlateau` | ausente (`lr` fixo) | `factor=0.5`, `lr_patience=2`, `min_lr=1e-4` | Reduz oscilações perto do mínimo na validação sem cortar o treino antes da hora. |
| `BiasedMF` (`reg_factors` / `reg_bias`) | `0.02` / `0.01` | `0.08` / `0.02` | Reduziu `MAE` no piloto de `0,6786` → `0,6670` (`RMSE`: `0,9340` → `0,9175`). |
| `PMF` / `NMF` (`reg_factors`) | `0.02` / `0.01` | `0.05` / `0.05` | Reduziu `MAE` do `PMF` de `0,6866` → `0,6812` e estabilizou o `NMF` (`RMSE` `0,9623` → `0,9601`). |
| `PureSVD` | não existia | `k=48`, `pos_excess` (`r - 3.0`) | Entregou o melhor ranking no piloto: `NDCG@10 = 0,1662`, `Precision@10 = 0,1397` em `<1s`. |
| `BPRMF` (`k`, `neg_samples`, `reg`, `epochs`) | `k=64`, `1` neg., `1e-4`, `15` ep. | `k=96`, `4` neg., `2e-3`, `40` ep. + ES `val_ndcg@10` | Elevou `NDCG@10` no piloto de `0,0958` → `0,1231` e `Coverage@10` de `0,89%` → `2,75%`. |
| `WeightedMF` (`lr`, `reg`, `neg_samples`, `neg_weight`) | `3e-3`, `1e-4`, `4`, `0.2` | `1e-3`, `0.10`, `8`, `0.8` + ES `val_ndcg@10` | Corrigiu o overfitting pós-época 7 e elevou `NDCG@10` no piloto de `0,0495` → `0,1132`. |
