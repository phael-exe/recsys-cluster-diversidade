# Resultados Completos — Fases 2 e 3: Clusterização, Inspeção e Diversidade (ML-32M)

Relatório consolidado da varredura completa das **Fases 2 e 3** sobre os **`50.977` filmes elegíveis** e **`6.374` usuários avaliáveis da validação** do MovieLens 32M, usando os embeddings aprendidos na Fase 1 v2 (`pure_svd`, `bpr_mf`, `weighted_mf` e `nmf`).

- **Execução completa no Colab:** commit `ef4510e` em [`notebooks/02_clusterizacao_e_diversidade_colab.ipynb`](../notebooks/02_clusterizacao_e_diversidade_colab.ipynb) (`432` combinações avaliadas).
- **Tabelas completas versionadas:** [`clustering_summary.csv`](assets/fase2_3/clustering_summary.csv), [`reranking_best_summary.csv`](assets/fase2_3/reranking_best_summary.csv) e [`reranking_all_variations.csv`](assets/fase2_3/reranking_all_variations.csv) (todos os `432` experimentos gerados com `seed=42` e gráficos de Pareto com legenda desacoplada).
- **Artefatos pesados completos (perfis e vetores por cluster):** preservados no Google Drive compartilhado em `MyDrive/recsys_cluster_diversidade/fase2_3_completo/`.

> **Nota de reprodutibilidade:** Baseline (`no_cluster`), `svd_kmeans_*`, `sparse_spherical_*`, `nmf_dominant` e `louvain_svd_*` reproduzem exatamente até a 6ª casa decimal entre a execução no Colab (`ef4510e`) e a reexecução local (`assets/fase2_3/`). Apenas `bpr_kmeans_*` (`MiniBatchKMeans`) apresenta pequena variação numérica na 3ª/4ª casa decimal por conta da ordem de redução paralela em CPU entre ambientes (`sil_cos = 0,3761` no Colab vs. `0,3746` local em `k=10`).

---

## 1. Fase 2 — Aprendizado e Inspeção dos Clusters (`50.977` filmes)

Foram avaliados **13 algoritmos/escalas de agrupamento** sem acesso aos rótulos editoriais de gênero durante o ajuste:

- **Espaço latente denso (L2-normalizado + `MiniBatchKMeans`):** `svd_kmeans` (`k=48` fatores do `PureSVD`) e `bpr_kmeans` (`k=96` fatores do `BPRMF`) em `k ∈ {10, 20, 30}`.
- **Baseline esparso direto (Hipótese H2):** `sparse_spherical` (`Spherical K-Means` sobre a matriz esparsa binária `item × usuário` para `rating >= 4.0`, esparsidade `99,82%`) em `k ∈ {10, 20, 30}` (`k=30` consolidou `29` clusters não vazios).
- **Fatoração não-negativa interpretável:** `nmf_dominant` (`argmax` sobre os `64` fatores latentes $Q \ge 0$ do `NMF`).
- **Comunidades em grafo de similaridade:** `louvain_svd` sobre o grafo simétrico dos Top-20 vizinhos por cosseno (`min_sim = 0,25`, fusão de comunidades `< 15` itens) nas resoluções `0.8`, `1.0` e `1.2`.

### 1.1. Comparação Quantitativa dos 13 Métodos

| Método | Algoritmo | Clusters | Tempo (s) | Tam. Mín. | Mediana | Máx. (% catálogo) | Entropia (bits) ↑ | Silhueta Cosseno ↑ | Silhueta Euclidiana ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `svd_kmeans_k10` | `kmeans` | 10 | 1,03 | 1.847 | 3.214,5 | 20.841 (40,9%) | 2,80 | 0,1452 | -0,3802 |
| `svd_kmeans_k20` | `kmeans` | 20 | 1,46 | 847 | 1.697,0 | 18.755 (36,8%) | 3,59 | 0,0993 | -0,4666 |
| `svd_kmeans_k30` | `kmeans` | 30 | 2,10 | 539 | 1.105,0 | 17.886 (35,1%) | 4,03 | 0,1060 | -0,6106 |
| `bpr_kmeans_k10` | `kmeans` | 10 | 2,01 | 1.323 | 2.073,0 | 27.157 (53,3%) | 2,37 | **0,3746** | **0,2806** |
| `bpr_kmeans_k20` | `kmeans` | 20 | 3,12 | 539 | 1.218,0 | 21.901 (43,0%) | 3,24 | 0,2992 | 0,2309 |
| `bpr_kmeans_k30` | `kmeans` | 30 | 4,35 | 408 | 770,0 | 19.289 (37,8%) | 3,78 | 0,2803 | 0,2260 |
| `sparse_spherical_k10` | `sparse_spherical_kmeans` | 10 | 1,94 | 1.702 | 3.084,5 | 20.141 (39,5%) | 2,78 | -0,0437 | -0,0780 |
| `sparse_spherical_k20` | `sparse_spherical_kmeans` | 20 | 3,32 | 458 | 1.065,5 | 19.616 (38,5%) | 3,31 | -0,0852 | -0,0437 |
| `sparse_spherical_k30` | `sparse_spherical_kmeans` | 29 | 6,68 | 328 | 838,0 | 19.002 (37,3%) | 3,74 | -0,0901 | -0,0160 |
| `nmf_dominant` | `nmf_dominant_factor` | **64** | **0,003** | 188 | 695,5 | **2.730 (5,4%)** | **5,76** | -0,0897 | -0,0545 |
| `louvain_svd_r0.8` | `louvain_topk_cosine` | 42 | 14,21 | 25 | 229,0 | 17.744 (34,8%) | 3,78 | -0,0793 | -0,7414 |
| `louvain_svd_r1` | `louvain_topk_cosine` | 52 | 11,66 | 24 | 193,0 | 17.869 (35,1%) | 3,90 | -0,0884 | -0,7150 |
| `louvain_svd_r1.2` | `louvain_topk_cosine` | 59 | 15,82 | 30 | 190,0 | 16.595 (32,6%) | 4,21 | -0,0738 | -0,6996 |

![Comparação dos Métodos de Clusterização no Catálogo ML-32M](assets/fase2_3/cluster_comparison.png)

### 1.2. Projeções PCA 2D: Clusters Descobertos vs. Gêneros Editoriais

As projeções abaixo comparam os agrupamentos não supervisionados (esquerda) com o primeiro gênero listado em `movies.csv` (direita), mostrando que os padrões latentes de consumo se organizam por **nichos comportamentais e afinidade real de público**, enquanto os rótulos editoriais (`Drama`, `Comedy`, `Action`) aparecem misturados por todo o espaço:

| `svd_kmeans_k20` (comunidades temáticas) | `louvain_svd_r0.8` (grafo de cosseno) |
| :---: | :---: |
| ![PCA 2D svd_kmeans_k20](assets/fase2_3/pca_2d_svd_kmeans_k20.png) | ![PCA 2D louvain_svd_r0.8](assets/fase2_3/pca_2d_louvain_svd_r0.8.png) |

| `bpr_kmeans_k20` (alta separação centro × cauda longa) | `nmf_dominant` (`64` fatores equilibrados) |
| :---: | :---: |
| ![PCA 2D bpr_kmeans_k20](assets/fase2_3/pca_2d_bpr_kmeans_k20.png) | ![PCA 2D nmf_dominant](assets/fase2_3/pca_2d_nmf_dominant.png) |

### 1.3. Interpretação Qualitativa dos Grupos Descobertos

1. **`svd_kmeans_k20` (nichos culturais, décadas e estilos):**
   - `C1` (`2.897` filmes) e `C2` (`2.786`): **Cinema Clássico e de Autor** (*Witness for the Prosecution*, *Sunset Blvd.*, *The Third Man*, *Metropolis*, *Ran*, *Werckmeister Harmonies*, *Mouchette*).
   - `C7` (`1.731`): **Comédia e Romance Pop dos anos 2000** (*The Hangover*, *Bruce Almighty*, *40-Year-Old Virgin*, *School of Rock*).
   - `C8` (`1.711`): **Blockbusters de Ação / Sci-Fi / IMAX** (*Matrix Reloaded/Revolutions*, *Avengers*, *I, Robot*, *Transformers: Age of Extinction*).
   - `C11` (`1.660`): **Terror e Suspense** (*Blair Witch Project*, *Shaun of the Dead*, *Scream*, *28 Days Later*).
   - `C13` (`1.373`) vs. `C14` (`1.331`): separação automática entre **Animações Clássicas Disney & Musicais** (*Snow White 1937*, *Mary Poppins*, *Sound of Music*) e **Animação Japonesa / Studio Ghibli** (*Spirited Away*, *Princess Mononoke*, *Wolf Children*, *The Wind Rises*) — mesmo ambos tendo gênero `Animation`.
   - `C0` (`18.755`, `mediana = 2` notas): agrupa principalmente filmes de cauda longa com baixíssimo suporte de avaliações junto a sucessos transversais assistidos por quase toda a base.

2. **`louvain_svd_r0.8` (`42` comunidades em grafo Top-20 sem fixar `k`):**
   - `C3` (`2.736`, mediana `19` notas): **Sci-Fi Filosófico e Cinema de Arte** (*Blade Runner*, *A Clockwork Orange*, *Taxi Driver*, *2001: A Space Odyssey*, *Werckmeister Harmonies*).
   - `C5` (`2.513`, mediana `71` notas): **Super-heróis e Ação Moderna** (*The Dark Knight*, *X-Men*, *Spider-Man*, *Minority Report*).
   - `C8` (`1.506`, mediana `87` notas): **Terror / Sci-Fi Clássico e Cult** (*The Shining*, *Jaws*, *Total Recall*, *Psycho*).
   - `C13` (`1.063`): **Animação Família & Aventura Moderna** (*Shrek*, *Finding Nemo*, *Monsters, Inc.*, *Pirates of the Caribbean*).

3. **`bpr_kmeans_k20` (por que a silhueta chegou a `0,299–0,375`, mas com maior concentração):**
   - O `C0` (`21.901` filmes, `43,0%`, `mediana = 2` notas) forma um núcleo compacto na borda da projeção PCA reunindo itens frios pouco avaliados (como visto no gráfico `pca_2d_bpr_kmeans_k20.png`), separando-os fortemente dos bolsões densos de filmes populares como `C6` (drama indie/festival: *The Lobster*, *Moonlight*, *Blue Valentine*), `C7` (cinema de arte: *In the Mood for Love*, *Stalker*, *Wild Strawberries*), `C12` (blockbusters recentes: *Avengers: Age of Ultron*, *World War Z*) e `C14` (terror B/cult: *Predator 2*, *Friday the 13th*).

4. **`nmf_dominant` (`64` fatores não-negativos, máxima uniformidade):**
   - Único método sem mega-cluster (`max = 5,36%`, entropia `5,76` bits), produzindo nichos coerentes como `C0` (fantasia sombria e *cult*: *Edward Scissorhands*, *The Nightmare Before Christmas*, *Beetlejuice*), `C7` (crime/drama clássico anos 70–90: *The Godfather I & II*, *Fargo*, *Reservoir Dogs*, *Dog Day Afternoon*) e `C13` (thrillers adultos e jornalismo: *Heat*, *The Firm*, *All the President's Men*).

---

## 2. Fase 3 — Reordenação Sem Cluster vs. Com Cluster (`432` variações)

Avaliamos a reordenação do pool Top-`200` candidatos por usuário (`6.374` usuários da validação) para os **3 recomendadores base** da Fase 1: `pure_svd` (`NDCG@10 = 0,1427`), `bpr_mf` (`NDCG@10 = 0,1192`) e `weighted_mf` (`NDCG@10 = 0,0952`), cruzando cada um com as **13 clusterizações** e as estratégias `mmr_cluster` (`λ ∈ {0.85, 0.70, 0.50, 0.30, 0.15}`), `smmr_cluster` (`λ ∈ {0.70, 0.50, 0.30}`) e `cluster_quota` (`max ∈ {1, 2, 3}`).

### 2.1. Melhores Configurações por Recomendador Base (`reranking_best_summary.csv`)

| Modelo Base | Cenário | Clusterização | Estratégia | Parâm. | Prec@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ | ILD@10 ↑ | Nov@10 ↑ | Cov@10 ↑ | Gini@10 ↓ | Clusters Dist.@10 ↑ |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pure_svd` | **Baseline sem cluster** | — | `no_cluster` | — | 0,1223 | 0,0596 | 0,1427 | 0,6695 | 10,25 | 1,91% | 0,9952 | 2,54 |
| `pure_svd` | Melhor `NDCG@10` com cluster | `bpr_kmeans_k10` | `mmr_cluster` | `lam=0.85` | **0,1238** | **0,0607** | **0,1439** | 0,6638 | 10,34 | 2,00% | 0,9951 | 2,09 |
| `pure_svd` | Melhor `ILD@10` (≥ 95% NDCG) | `louvain_svd_r0.8` | `mmr_cluster` | `lam=0.5` | 0,1181 | 0,0561 | 0,1384 | 0,6934 | 10,15 | 1,84% | 0,9955 | 7,50 |
| `pure_svd` | Melhor `ILD@10` (≥ 90% NDCG) | `louvain_svd_r0.8` | `cluster_quota` | `max=1` | 0,1064 | 0,0504 | 0,1294 | **0,7150** | 10,10 | 1,85% | 0,9956 | **10,00** |
| `pure_svd` | Maior cobertura de catálogo | `bpr_kmeans_k20` | `smmr_cluster` | `lam=0.3` | 0,0646 | 0,0292 | 0,0816 | 0,6957 | **11,17** | **4,27%** | **0,9843** | 3,74 |
| `bpr_mf` | **Baseline sem cluster** | — | `no_cluster` | — | 0,1019 | 0,0489 | 0,1192 | 0,6499 | 10,40 | 4,46% | 0,9936 | 2,33 |
| `bpr_mf` | Melhor `NDCG@10` com cluster | `bpr_kmeans_k30` | `mmr_cluster` | `lam=0.7` | **0,1045** | **0,0505** | **0,1208** | 0,6514 | 10,42 | 4,50% | 0,9935 | 2,66 |
| `bpr_mf` | Melhor `ILD@10` (≥ 95% NDCG) | `louvain_svd_r0.8` | `mmr_cluster` | `lam=0.3` | 0,0976 | 0,0464 | 0,1145 | 0,6979 | 10,25 | 3,91% | 0,9948 | 8,54 |
| `bpr_mf` | Melhor `ILD@10` (≥ 90% NDCG) | `louvain_svd_r1` | `cluster_quota` | `max=1` | 0,0893 | 0,0401 | 0,1076 | **0,7139** | 10,21 | 3,57% | 0,9954 | **9,93** |
| `bpr_mf` | Maior cobertura de catálogo | `bpr_kmeans_k30` | `smmr_cluster` | `lam=0.3` | 0,0593 | 0,0260 | 0,0694 | 0,6990 | **11,12** | **6,56%** | **0,9845** | 3,67 |
| `weighted_mf` | **Baseline sem cluster** | — | `no_cluster` | — | 0,0820 | 0,0388 | 0,0952 | 0,6710 | 10,01 | 1,51% | 0,9972 | 2,02 |
| `weighted_mf` | Melhor `NDCG@10` com cluster | `bpr_kmeans_k20` | `mmr_cluster` | `lam=0.7` | **0,0836** | **0,0400** | **0,0964** | 0,6687 | 9,99 | 1,45% | 0,9974 | 2,10 |
| `weighted_mf` | Melhor `ILD@10` (≥ 95% NDCG) | `louvain_svd_r0.8` | `mmr_cluster` | `lam=0.3` | 0,0798 | 0,0372 | 0,0924 | 0,7086 | 10,02 | 1,48% | 0,9974 | 8,78 |
| `weighted_mf` | Melhor `ILD@10` (≥ 90% NDCG) | `louvain_svd_r1` | `cluster_quota` | `max=1` | 0,0737 | 0,0323 | 0,0868 | **0,7195** | 10,03 | 1,46% | 0,9975 | **9,98** |
| `weighted_mf` | Maior cobertura de catálogo | `nmf_dominant` | `smmr_cluster` | `lam=0.3` | 0,0469 | 0,0198 | 0,0525 | 0,7191 | **10,50** | **2,86%** | **0,9916** | 9,17 |

*(Nota: na execução Colab `ef4510e`, os cenários com `bpr_kmeans` tiveram valores próximos: `pure_svd` melhor NDCG `0,1441` em `k10` e cobertura `4,30%` em `k30`; `bpr_mf` melhor NDCG `0,1209` em `k20` e cobertura `6,50%` em `k30`; `weighted_mf` melhor NDCG `0,0972` em `k30`.)*

### 2.2. Fronteiras de Pareto (`NDCG@10` vs. `ILD@10` e `Cobertura@10`)

![Fronteira Pareto — Base pure_svd](assets/fase2_3/pareto_pure_svd.png)
![Fronteira Pareto — Base bpr_mf](assets/fase2_3/pareto_bpr_mf.png)
![Fronteira Pareto — Base weighted_mf](assets/fase2_3/pareto_weighted_mf.png)

### 2.3. Curva de Controle (`λ` e Cota `max`) sobre `pure_svd + louvain_svd_r0.8`

| Estratégia | Parâmetro | Precision@10 | NDCG@10 (Δ vs Base) | ILD@10 (Δ vs Base) | Coverage@10 | Clusters Distintos@10 | Máx. itens/cluster |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_cluster` (Base) | — | 0,1223 | `0,1427` (0,0%) | `0,6695` (0,0%) | 1,91% | 2,54 | 7,39 |
| `mmr_cluster` | `lam=0.85` | 0,1220 | `0,1422` (-0,3%) | `0,6762` (+1,0%) | 1,87% | 6,15 | 3,25 |
| `mmr_cluster` | `lam=0.70` | 0,1206 | `0,1408` (-1,3%) | `0,6832` (+2,0%) | 1,85% | 6,64 | 2,86 |
| `mmr_cluster` | `lam=0.50` | 0,1181 | `0,1384` (-3,0%) | `0,6934` (+3,6%) | 1,84% | 7,50 | 2,37 |
| `mmr_cluster` | `lam=0.30` | 0,1146 | `0,1353` (-5,2%) | `0,7039` (+5,1%) | 1,83% | 8,72 | 1,85 |
| `mmr_cluster` | `lam=0.15` | 0,1079 | `0,1304` (-8,6%) | `0,7134` (+6,6%) | 1,84% | 9,86 | 1,13 |
| `cluster_quota` | `max=3` | 0,1204 | `0,1411` (-1,1%) | `0,6818` (+1,8%) | 1,90% | 6,14 | 2,82 |
| **`cluster_quota`** | **`max=2`** | **0,1180** | **`0,1392` (-2,4%)** | **`0,6927` (+3,5%)** | **1,87%** | **6,85** | **2,00** |
| `cluster_quota` | `max=1` | 0,1064 | `0,1294` (-9,3%) | `0,7150` (+6,8%) | 1,85% | 10,00 | 1,00 |
| `smmr_cluster` | `lam=0.70` | 0,0890 | `0,1050` (-26,4%) | `0,6975` (+4,2%) | **3,59%** | 6,66 | 2,83 |
| `smmr_cluster` | `lam=0.50` | 0,0781 | `0,0935` (-34,5%) | `0,7054` (+5,4%) | **3,82%** | 7,15 | 2,51 |
| `smmr_cluster` | `lam=0.30` | 0,0667 | `0,0829` (-41,9%) | `0,7110` (+6,2%) | **4,00%** | 7,52 | 2,33 |

### 2.4. Síntese Científica sobre as Hipóteses

1. **Confirmação da Hipótese H1 (Trade-off controlado entre relevância e diversidade):**
   - Em **todos os 3 recomendadores base**, aplicar diversificação suave sobre clusters latentes pode inclusive **elevar levemente o `NDCG@10`** acima do ranking puro (`pure_svd`: `+0,9%`, `bpr_mf`: `+1,3%`, `weighted_mf`: `+1,3%`), pois desagrupa filmes quase redundantes dentro do topo da fila.
   - Na faixa prática de perda controlada (`<= 5%` de queda em `NDCG@10`), **`louvain_svd_r0.8` + `mmr_cluster` (ou `cluster_quota max=2`)** domina a fronteira em todos os 3 modelos: no `pure_svd`, `cluster_quota max=2` perde apenas `-2,4%` em `NDCG@10` (`0,1427 → 0,1392`), eleva `ILD@10` de `0,6695 → 0,6927` e reduz o domínio do maior grupo na lista de `7,39` para `2,00` filmes (`6,85` clusters distintos em 10 posições).
   - Já o **`SMMR-Cluster` (*Liakhnovich et al., SIGIR 2025*)** cria um regime complementar focado em catálogo: praticamente **dobra a cobertura agregada** em todos os modelos (`pure_svd`: `1,91% → 4,27%`, `bpr_mf`: `4,46% → 6,56%`, `weighted_mf`: `1,51% → 2,86%`) e reduz o índice de Gini, ao custo esperado de maior queda de `NDCG@10` pela amostragem estocástica.

2. **Avaliação da Hipótese H2 (Espaço Latente / Comunidades vs. Dados Esparsos Brutos):**
   - Na qualidade intrínseca dos clusters, **`sparse_spherical` (`k=10, 20, 29`) obteve silhueta cosseno negativa em todas as escalas (`-0,0437` a `-0,0901`)**, ao passo que `svd_kmeans` (`+0,0993` a `+0,1452`) e `bpr_kmeans` (`+0,2803` a `+0,3746`) formaram partições geometricamente coesas.
   - Na fronteira de Pareto (`NDCG@10 vs. ILD@10`), **comunidades em espaço latente (`louvain_svd` e `nmf_dominant`) dominam `sparse_spherical` em toda a região de alta diversidade (`ILD@10 >= 0,683`)**, atingindo `ILD@10 = 0,6917–0,7150` com `8,8–10,0` clusters distintos no `pure_svd` (mantendo ≥ 90% do `NDCG@10`), enquanto `sparse_spherical` estagna no máximo em `ILD@10 = 0,6827` e `3,55` clusters distintos (embora em `k=30` com `max=3` consiga superar o `K-Means` plano em `k=10`/`k=20`, ambos ainda ficam atrás de `louvain_svd` e `nmf_dominant`).

3. **Efeito da escala (`k=10, 20, 30` vs. `Louvain r=0.8, 1.0, 1.2`):**
   - Aumentar `k` de `10 → 30` reduz o tamanho do mega-cluster (`40,9% → 35,1%` no SVD; `53,3% → 37,8%` no BPR) e melhora `ILD@10` na reordenação (`svd_kmeans + mmr lam=0.5`: `0,6645 → 0,6690`).
   - Entre as resoluções de Louvain, `r=0.8` (`42` comunidades), `r=1.0` (`52`) e `r=1.2` (`59`) geram curvas muito próximas no Pareto, com **`r=0.8` entregando o melhor `ILD@10` mantendo ≥ 95% de `NDCG@10` em todos os 3 recomendadores base**.

---

## 3. Exemplos Qualitativos Reais (`pure_svd + svd_kmeans_k10`)

### Usuário `16` (`22` positivos na validação)
- **Amostra no treino (`rating >= 4.0`):** *Inception (C0)*, *The Bourne Legacy (C3)*, *Snowden (C3)*, *John Wick: Chapter Two (C3)*, *The Accountant (C3)*, *Déjà Vu (C3)*.
- **Top-10 `no_cluster`:** **8 dos 10 filmes** saem do mesmo cluster `C0` (*Casino Royale*, *Gladiator*, *A Beautiful Mind*, *Good Will Hunting*, *Avatar*, *The Prestige* ✓, *The Last Samurai*, *The Martian*, *The Imitation Game* ✓) + *Taken* (`C3`).
- **Top-10 `mmr_cluster (λ=0.50)`:** cai para `5` filmes em `C0` e intercala `C3` (*Taken*, *300*), `C4` (*Intouchables*), `C2` (*American Gangster*) e `C8` (*Spy Game*), levando a recomendação de `2` para **`5` clusters distintos**.
- **Top-10 `smmr_cluster (λ=0.50)`:** explora filmes menos óbvios de `C2` e `C8`, acertando *Gone Girl* ✓ em `C2`.
- **Top-10 `cluster_quota (max=2)`:** trava no máximo `2` itens por grupo (`C0, C3, C4, C2, C8`), entregando **`5` grupos equilibrados (`2` itens cada)** na mesma lista.

### Usuário `28` (`33` positivos na validação)
- **Amostra no treino (`rating >= 4.0`):** *Taxi Driver (C0)*, *Rob Roy (C0)*, *Hell or High Water (C2)*, *The Big Sick (C2)*, *The Martian (C0)*, *The Revenant (C2)*.
- **Top-10 `no_cluster`:** `6` itens em `C0` (*12 Angry Men*, *Gone with the Wind*, *Ben-Hur*, *The City of Lost Children*, *My Fair Lady*, etc.) e acerto *Miller's Crossing* ✓ (`C9`).
- **Top-10 `mmr_cluster (λ=0.50)` e `cluster_quota (max=2)`:** introduzem *Dirty Harry* (`C5`), *Dallas Buyers Club* (`C2`) e *Shutter Island* (`C4`), preservando o acerto *Miller's Crossing* ✓ (`C9`).

---

## 4. Próximos Passos para a Entrega Final / Artigo

1. **Avaliação única no conjunto de teste congelado (`teste.parquet`, `4.275` usuários):** rodar `run_clustering_and_rerank.py` com `--eval-test` apenas na configuração final escolhida pelo grupo (sugestão principal: `pure_svd` + `louvain_svd_r0.8` + `mmr_cluster (lam=0.50)` / `cluster_quota (max=2)`, além de `bpr_mf` + `smmr_cluster` para cobertura).
2. **Refinamento opcional da cauda longa:** ajustar o K-Means filtrando filmes com suporte mínimo (ex.: `>= 20` avaliações) e atribuindo itens raros ao centróide mais próximo, evitando que o mega-cluster frio (`35%–53%`) distorça os perfis de `K-Means`.
