# Avaliação Final no Teste Congelado e Testes Estatísticos Pareados (ML-32M)

Avaliação **única e oficial** das configurações finais pré-selecionadas na validação sobre o conjunto de **teste temporal congelado** (`teste.parquet`, `>= 2020-11-05T19:45:35Z`, **`4.275` usuários avaliáveis**, mascarando itens vistos no treino + validação), executada via [`scripts/eval_test_and_stats.py`](../scripts/eval_test_and_stats.py).

- **Tabelas completas:** [`test_results.csv`](assets/teste_final/test_results.csv) e [`wilcoxon_stats.csv`](assets/teste_final/wilcoxon_stats.csv).
- **Testes estatísticos:** Teste de postos sinalizados de **Wilcoxon pareado por usuário** (bilateral, $N = 4.275$) + **Intervalo de Confiança de 95%** sobre a diferença pareada média ($\Delta_u = m_u(A) - m_u(B)$) para `NDCG@10` e `ILD_genre@10`.

---

## 1. Resultados no Conjunto de Teste Congelado (`4.275` usuários)

| Modelo Base | Configuração | Prec@10 ↑ | NDCG@10 ↑ | ILD@10 ↑ | Cov@10 ↑ | Gini@10 ↓ | Clusters Dist.@10 ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `most_popular` | Baseline não personalizado | 0,0738 | 0,0868 | 0,7102 | 0,60% | 0,9990 | — |
| `pure_svd` | **Baseline `no_cluster`** | 0,1209 | **0,1482** | 0,6743 | 1,94% | 0,9946 | 5,74 |
| `pure_svd` | **`louvain_r0.8 + mmr (λ=0.50)`** | 0,1189 | 0,1459 (`-1,51%`) | **0,6961 (`+3,23%`)** | 1,84% | 0,9950 | 7,54 |
| `pure_svd` | **`louvain_r0.8 + quota (max=2)`** | 0,1171 | 0,1450 (`-2,11%`) | **0,6954 (`+3,12%`)** | 1,91% | 0,9949 | 6,88 |
| `pure_svd` | `louvain_r0.8 + quota (max=1)` | 0,1086 | 0,1379 (`-6,91%`) | **0,7173 (`+6,37%`)** | 1,88% | 0,9951 | **10,00** |
| `pure_svd` | `bpr_kmeans_k10 + mmr (λ=0.85)` | 0,1218 | 0,1490 (`+0,59%` n.s.) | 0,6695 (`-0,71%`) | 1,98% | 0,9945 | 2,10 |
| `pure_svd` | `nmf_dominant + quota (max=2)` | 0,1194 | 0,1471 (`-0,69%` n.s.) | 0,6813 (`+1,04%`) | 1,97% | 0,9945 | 8,04 |
| `pure_svd` | `bpr_kmeans_k20 + smmr (λ=0.30)` | 0,0608 | 0,0826 (`-44,3%`) | 0,6965 (`+3,30%`) | **4,17%** | **0,9832** | 3,83 |
| `pure_svd` | `sparse_spherical_k20 + mmr (λ=0.50)` *(ctrl H2)* | 0,1150 | 0,1412 (`-4,68%`) | 0,6773 (`+0,45%`) | 1,92% | 0,9946 | 2,89 |
| `pure_svd` | `sparse_spherical_k30 + quota (max=2)` *(ctrl H2)* | 0,1107 | 0,1400 (`-5,48%`) | 0,6821 (`+1,16%`) | 1,88% | 0,9951 | 3,86 |
| `bpr_mf` | **Baseline `no_cluster`** | 0,1042 | 0,1231 | 0,6509 | 4,14% | 0,9929 | 4,82 |
| `bpr_mf` | `louvain_r0.8 + quota (max=2)` | 0,1016 | **0,1216 (`-1,26%` n.s.)** | **0,6875 (`+5,62%`)** | 3,67% | 0,9940 | 6,56 |
| `bpr_mf` | `louvain_r0.8 + mmr (λ=0.30)` | 0,0997 | 0,1186 (`-3,69%`) | **0,6997 (`+7,49%`)** | 3,62% | 0,9943 | 8,59 |
| `bpr_mf` | `bpr_kmeans_k30 + smmr (λ=0.30)` | 0,0542 | 0,0655 (`-46,8%`) | 0,6955 (`+6,85%`) | **6,08%** | **0,9827** | 3,80 |
| `bpr_mf` | `sparse_spherical_k20 + mmr (λ=0.30)` *(ctrl H2)* | 0,0971 | 0,1145 (`-6,98%`) | 0,6598 (`+1,36%`) | 4,03% | 0,9932 | 3,13 |
| `weighted_mf` | **Baseline `no_cluster`** | 0,0822 | 0,0974 | 0,6718 | 1,47% | 0,9969 | 5,02 |
| `weighted_mf` | `louvain_r0.8 + quota (max=2)` | 0,0814 | **0,0968 (`-0,59%` n.s.)** | **0,6998 (`+4,17%`)** | 1,45% | 0,9970 | 6,51 |
| `weighted_mf` | `louvain_r0.8 + mmr (λ=0.30)` | 0,0799 | **0,0953 (`-2,12%` n.s.)** | **0,7095 (`+5,61%`)** | 1,44% | 0,9970 | 8,83 |
| `weighted_mf` | `nmf_dominant + smmr (λ=0.30)` | 0,0433 | 0,0509 (`-47,7%`) | 0,7183 (`+6,91%`) | **2,67%** | **0,9908** | 9,19 |

*(n.s. = diferença não estatisticamente significativa no teste de Wilcoxon pareado com $\alpha = 0{,}05$.)*

---

## 2. Principais Testes Estatísticos Pareados (Wilcoxon + IC 95%)

### 2.1. Confirmação da Hipótese H1 (Diversidade com perda mínima ou nula de relevância)

| Comparação (Teste, $N = 4.275$) | $\Delta$ `NDCG@10` (IC 95%) | $p$-valor `NDCG` | $\Delta$ `ILD@10` (IC 95%) | $p$-valor `ILD` |
| :--- | :---: | :---: | :---: | :---: |
| `pure_svd`: `louvain_r0.8 + mmr λ=0.50` vs. `no_cluster` | `-0,0022` (`-1,51%`) `[-0,0035; -0,0010]` | `0,013` | **`+0,0218` (`+3,23%`)** `[+0,0202; +0,0234]` | **`4,8e-132`** |
| `pure_svd`: `louvain_r0.8 + quota max=2` vs. `no_cluster` | `-0,0031` (`-2,11%`) `[-0,0044; -0,0019]` | `3,2e-4` | **`+0,0211` (`+3,12%`)** `[+0,0194; +0,0227]` | **`8,4e-120`** |
| `pure_svd`: `nmf_dominant + quota max=2` vs. `no_cluster` | `-0,0010` (`-0,69%`) `[-0,0018; -0,0002]` | **`0,060` (n.s.)** | **`+0,0070` (`+1,04%`)** `[+0,0060; +0,0080]` | **`1,8e-42`** |
| `bpr_mf`: `louvain_r0.8 + quota max=2` vs. `no_cluster` | `-0,0016` (`-1,26%`) `[-0,0032; +0,0000]` | **`0,571` (n.s.)** | **`+0,0366` (`+5,62%`)** `[+0,0344; +0,0388]` | **`4,1e-203`** |
| `weighted_mf`: `louvain_r0.8 + quota max=2` vs. `no_cluster` | `-0,0006` (`-0,59%`) `[-0,0019; +0,0008]` | **`0,300` (n.s.)** | **`+0,0280` (`+4,17%`)** `[+0,0262; +0,0299]` | **`6,8e-178`** |
| `pure_svd`: `bpr_kmeans_k10 + mmr λ=0.85` vs. `no_cluster` | `+0,0009` (`+0,59%`) `[-0,0000; +0,0018]` | **`0,980` (n.s.)** | `-0,0048` (`-0,71%`) `[-0,0058; -0,0037]` | `1,9e-19` |

### 2.2. Confirmação da Hipótese H2 (Espaço Latente vs. Matriz Esparsa Bruta no Teste)

| Comparação Direta H2 (mesma estratégia de re-ranking) | $\Delta$ `NDCG@10` (Latente − Esparso) | $p$-valor `NDCG` | $\Delta$ `ILD@10` (Latente − Esparso) | $p$-valor `ILD` |
| :--- | :---: | :---: | :---: | :---: |
| `pure_svd` (`mmr λ=0.50`): `louvain_r0.8` vs. `sparse_spherical_k20` | **`+0,0047` (`+3,32%`)** | **`2,1e-11`** | **`+0,0187` (`+2,77%`)** | **`3,4e-77`** |
| `pure_svd` (`quota max=2`): `louvain_r0.8` vs. `sparse_spherical_k30` | **`+0,0050` (`+3,56%`)** | **`7,3e-8`** | **`+0,0132` (`+1,94%`)** | **`4,1e-34`** |
| `bpr_mf` (`mmr λ=0.30`): `louvain_r0.8` vs. `sparse_spherical_k20` | **`+0,0041` (`+3,54%`)** | **`1,1e-5`** | **`+0,0399` (`+6,05%`)** | **`5,0e-160`** |

---

## 3. Síntese Pronta para a Apresentação (Resultados & Conclusão)

1. **H1 confirmada fora da amostra (teste congelado):** `PureSVD + Louvain (r=0.8)` com `MMR (λ=0.50)` ou `Cota (max=2)` retém **97,9%–98,5% do `NDCG@10`** enquanto eleva `ILD@10` em **`+3,1%` a `+3,2%`** com significância extrema ($p < 10^{-119}$). No `BPRMF` e no `WeightedMF`, `Louvain + Cota (max=2)` eleva `ILD@10` em **`+4,2%` a `+5,6%`** ($p < 10^{-177}$) **sem queda estatisticamente significativa de `NDCG@10`** ($p = 0{,}571$ e $p = 0{,}300$).
2. **Ganho leve de `NDCG@10` com MMR suave era ruído (transparência científica):** o pequeno aumento médio observado em `bpr_kmeans + mmr` suave (`+0,6%` a `+2,1%`) **não foi estatisticamente significativo** no Wilcoxon pareado ($p \ge 0{,}29$ nos três modelos) — ou seja, diversificação suave mantém a relevância empatada, sem ganho real garantido.
3. **H2 confirmada com dominância dupla no teste:** sob a mesma estratégia de reordenação, `louvain_svd_r0.8` supera `sparse_spherical` **simultaneamente em `NDCG@10` (`+3,3%` a `+3,6%`, $p \le 1{,}1 \times 10^{-5}$) e em `ILD@10` (`+1,9%` a `+6,1%`, $p \le 4{,}1 \times 10^{-34}$)**.
