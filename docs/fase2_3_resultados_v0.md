# Resultados v0 — Fases 2 e 3: Clusterização, Inspeção e Diversidade (ML-32M Completo)

Relatório da execução completa **v0** sobre os **`50.977` filmes elegíveis** e **`6.374` usuários avaliáveis da validação** (usando o recomendador base `PureSVD` da Fase 1 v2 com `NDCG@10 = 0,1427`).

---

## 1. Fase 2 — Aprendizado e Inspeção dos Clusters

### 1.1. Varredura de `k` (`PureSVD + K-Means`, amostra estratificada de 5.000 filmes)

| $k$ | Tempo (s) | Silhouette (Cosseno) ↑ | Maior Cluster (% catálogo) | Entropia de Tamanhos (bits) ↑ |
| :---: | :---: | :---: | :---: | :---: |
| 10 | 1,57 | **0,1452** | 40,9% | 2,80 |
| **20** | 2,74 | 0,1020 | 36,8% | 3,59 |
| 30 | 4,20 | 0,1060 | 35,1% | 4,03 |
| 50 | 6,90 | 0,1067 | 34,1% | 4,55 |

Adotamos `k = 20` como referência comparativa por equilibrar granularidade temática (`mediana = 1.697` filmes/grupo) e estabilidade de Silhouette (`~0,10`).

### 1.2. Comparação dos Métodos Não Supervisionados (`50.977` filmes)

| Método | Clusters Ativos | Tempo (s) | Silhouette (Cosseno) ↑ | Mediana / Máx. Tamanho | % no Maior Cluster ↓ | Entropia (bits) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `svd_kmeans_k20` | 20 | 2,47 | 0,0993 | 1.697 / 18.755 | 36,8% | 3,59 |
| `bpr_kmeans_k20` | 20 | 5,49 | **0,2992** | 1.218 / 21.901 | 43,0% | 3,24 |
| `nmf_dominant` | **64** | **0,01** | -0,0897 | 695,5 / 2.730 | **5,4%** | **5,76** |
| `sparse_spherical_k20` | 20 | 4,55 | -0,0852 | 1.065,5 / 19.616 | 38,5% | 3,31 |
| `louvain_svd_m20` | 52 | 24,30 | -0,0884 | 193 / 17.869 | 35,1% | 3,90 |

### 1.3. O que foi descoberto na inspeção qualitativa (sem usar rótulos de gênero no treino)

- **`svd_kmeans_k20` separou nichos culturais e épocas cinematográficas reais:**
  - `C1` (`2.897` filmes) e `C2` (`2.786` filmes): **Cinema Clássico & Arte/Autor** (*Witness for the Prosecution*, *Sunset Blvd.*, *The Third Man*, *Metropolis*, *Ran*, *Werckmeister Harmonies*, *Mouchette*).
  - `C7` (`1.731` filmes): **Comédia/Romance Pop 2000s** (*The Hangover*, *Bruce Almighty*, *40-Year-Old Virgin*, *School of Rock*).
  - `C8` (`1.711` filmes): **Blockbusters Ação/Sci-Fi** (*Matrix Reloaded/Revolutions*, *Avengers*, *I, Robot*, *Transformers*).
  - `C11` (`1.660` filmes): **Terror & Suspense** (*Blair Witch Project*, *Shaun of the Dead*, *Scream*, *28 Days Later*).
  - `C13` (`1.373` filmes): **Musicais & Animações Clássicas/Disney** (*Snow White 1937*, *Mary Poppins*, *Sound of Music*, *Pinocchio*).
  - `C14` (`1.331` filmes): **Animação Japonesa / Studio Ghibli & Fantasia** (*Spirited Away*, *Princess Mononoke*, *Wolf Children*, *The Wind Rises*) — separado automaticamente das animações Disney mesmo compartilhando o gênero editorial `Animation`!
  - `C0` (`18.755` filmes, `mediana = 2` notas): concentra filmes de cauda longa com pouquíssimas avaliações + clássicos amplos assistidos por quase toda a base.
- **`louvain_svd_m20` (Keerthika et al., 2026)** descobriu `52` comunidades finas sem precisar fixar `k` (ex.: `C2` Clássicos de Hollywood *Casablanca / Citizen Kane*, `C3` Sci-Fi Filosófico *Blade Runner / 2001*, `C7` Super-heróis *X-Men / Spider-Man*, `C10` Documentários & Dramas Históricos).
- **`nmf_dominant`** dividiu o catálogo nos grupos de tamanho mais equilibrado (`5,36%` no maior cluster, entropia `5,76` bits), agrupando nichos muito coerentes como `C0` Fantasia Sombria (*Edward Scissorhands / Nightmare Before Christmas*) e `C7` Crime dos anos 70/90 (*The Godfather I & II / Fargo / Reservoir Dogs*).

---

## 2. Fase 3 — Comparação Sem Cluster vs. Com Cluster (`6.374` usuários, pool Top-200 do `PureSVD`)

| Clusterização | Estratégia | Parâmetro | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ | ILD Gêneros@10 ↑ | Novelty@10 ↑ | Coverage@10 ↑ | Clusters Distintos@10 ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| — | **`no_cluster` (Base)** | — | **0,1223** | **0,0596** | 0,1427 | 0,6695 | 10,25 | 1,91% | 3,68 |
| `svd_kmeans_k20` | `mmr_cluster` | `λ=0.85` | **0,1229** | 0,0593 | **0,1429** | 0,6661 | 10,31 | 1,95% | 4,33 |
| `svd_kmeans_k20` | `mmr_cluster` | `λ=0.50` | 0,1176 | 0,0556 | 0,1369 | 0,6672 | 10,47 | 2,01% | 6,27 |
| `svd_kmeans_k20` | `mmr_cluster` | `λ=0.15` | 0,0980 | 0,0449 | 0,1205 | 0,6843 | 10,72 | 2,11% | 9,53 |
| `svd_kmeans_k20` | `smmr_cluster` | `λ=0.50` | 0,0748 | 0,0333 | 0,0903 | 0,6919 | 10,98 | **3,89%** | 6,69 |
| `louvain_svd_m20` | `mmr_cluster` | `λ=0.50` | 0,1183 | 0,0558 | 0,1381 | **0,6916** | 10,16 | 1,86% | 7,61 |
| `louvain_svd_m20` | `mmr_cluster` | `λ=0.30` | 0,1141 | 0,0533 | 0,1344 | **0,7020** | 10,13 | 1,87% | 8,81 |
| `louvain_svd_m20` | `cluster_quota` | `max=1` | 0,1061 | 0,0497 | 0,1287 | **0,7129** | 10,11 | 1,87% | **10,00** |
| `louvain_svd_m20` | `smmr_cluster` | `λ=0.50` | 0,0783 | 0,0351 | 0,0940 | 0,7059 | 10,73 | **3,80%** | 7,32 |
| `nmf_dominant` | `mmr_cluster` | `λ=0.30` | 0,1172 | 0,0558 | 0,1378 | 0,6878 | 10,22 | 1,99% | 9,54 |
| `nmf_dominant` | `cluster_quota` | `max=1` | 0,1139 | 0,0536 | 0,1354 | 0,6917 | 10,23 | 2,03% | **10,00** |
| `sparse_spherical_k20` | `mmr_cluster` | `λ=0.30` | 0,1094 | 0,0513 | 0,1275 | 0,6753 | 10,47 | 1,95% | 3,06 |

### Achados Diretos sobre as Hipóteses do Artigo
1. **Confirmação de H1 (Equilíbrio Relevância × Diversidade):**
   - Com **`louvain_svd_m20 + mmr_cluster (λ=0.50)`**, os clusters distintos por lista **mais que dobram (`3,68 → 7,61`)** e `ILD@10` sobe de `0,6695 → 0,6916`, com perda controlada de apenas **`-3,2%` em `NDCG@10`** (`0,1427 → 0,1381`).
   - Com **`louvain_svd_m20 + cluster_quota (max=1)`**, cada lista traz **10 clusters distintos** (`ILD@10 = 0,7129`, superando `most_popular = 0,7119`), mantendo `NDCG@10 = 0,1287`.
   - Já o **`SMMR-Cluster` (`Liakhnovich et al., SIGIR 2025`)** quase **dobra a cobertura agregada do catálogo (`1,91% → 3,89%–4,27%`)** e reduz a concentração (`Gini: 0,9952 → 0,9844`, `Entropia: 8,38 → 10,06` bits), às custas de queda maior de `NDCG@10` pela amostragem estocástica.
2. **Confirmação de H2 (Espaço Latente / Comunidades vs. Dados Esparsos Brutos):**
   - **`sparse_spherical_k20`** (direto na matriz `99,82%` esparsa sem fatoração latente) ficou preso a uma média de **`3,06` clusters distintos** e atingiu no máximo `ILD@10 = 0,675`, sendo **dominado** na fronteira de Pareto por **`louvain_svd_m20`** e **`nmf_dominant`** (que alcançam `ILD@10 = 0,692–0,713` com `NDCG@10` maior).

---

## 3. Exemplo Qualitativo Real (Usuário `16` — 22 positivos na validação)

- **Histórico no treino:** *Inception (C0)*, *The Bourne Legacy (C8)*, *Snowden (C10)*, *John Wick: Chapter Two (C8)*, *The Accountant (C8)*.
- **Top-10 `no_cluster` (`PureSVD`):** `7` dos `10` filmes vieram do mesmo cluster `C0` (*Casino Royale*, *Gladiator*, *A Beautiful Mind*, *Good Will Hunting*, *Avatar*, *The Prestige* ✓, *The Last Samurai*), repetindo blocos parecidos.
- **Top-10 `mmr_cluster (λ=0.50)` (`svd_kmeans_k20`):** caiu de `7` para `4` itens em `C0` e passou a intercalar filmes de `C18` (*Taken*), `C10` (*The Martian*, *The Imitation Game* ✓), `C5` (*Skyfall*), `C8` (*The Avengers*) e `C9` (*Intouchables*).
- **Top-10 `cluster_quota (max=2)`:** limitou a no máximo 2 filmes por cluster, trazendo `6` grupos distintos na mesma lista (`C0, C18, C10, C5, C8, C9`) mantendo o acerto *The Imitation Game* ✓.

---

## 4. Próximos Passos para Discutir com o Grupo
1. Refinar `k` do `SVD+KMeans` e `BPR+KMeans` tratando a cauda longa (ou testando `k=30` / clusterização ponderada nos itens com `>= 20` notas vs propagação para itens raros — reduzindo o mega-cluster `C0` de `36,8%`).
2. Testar também **`BPRMF` (`Coverage@10 = 4,46%`)** como recomendador base na Fase 3 para comparar sua fronteira de Pareto contra a do `PureSVD`.
3. Após congelar a melhor combinação `(recomendador + clusterização + estratégia)`, rodar **uma única vez no `teste.parquet` congelado** (`--eval-test`) e gerar as figuras finais do artigo.
