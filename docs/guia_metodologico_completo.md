# Guia Metodológico Completo — Dataset, Algoritmos e Impacto nos Resultados

Documento de referência para discussão em grupo e redação do artigo. Reúne em um único lugar:
1. **Estrutura do MovieLens 32M e protocolo temporal** (por que cada regra de divisão existe).
2. **Baselines e algoritmos de Fatoração de Matrizes (Fase 1)** — formulação matemática, diferenças entre predição explícita e ranking implícito e por que isso determinou o comportamento nos resultados.
3. **Algoritmos de clusterização não supervisionada (Fase 2)** — como a geometria de cada modelo latente moldou os clusters descobertos.
4. **Estratégias de reordenação com diversidade (Fase 3)** e **definição exata de todas as métricas** usadas para validar as hipóteses **H1** e **H2**.

---

## 1. O Dataset (`MovieLens 32M`) e o Protocolo Temporal

Os números abaixo vêm diretamente da auditoria de integridade (`auditoria.json`) embutida no pacote oficial `ml32m_preparado_ee1cff3601a62ff7.zip`.

### 1.1. Perfil da Base Bruta (`ml-32m`)

| Estatística | Valor observado | Implicação para o projeto |
| :--- | :---: | :--- |
| Avaliações totais | **32.000.204** (`1995-01-09` a `2023-10-13` UTC) | Escala real em que $O(N^2)$ ingênuo em matrizes densas é inviável (~`17,6` bilhões de pares brutos; ~`8,69` bilhões no treino elegível). |
| Usuários / Filmes no catálogo | **200.948** usuários / **87.585** filmes (`84.432` avaliados) | `3.153` filmes do catálogo não possuem nenhuma nota na base bruta. |
| Esparsidade global | **99,818%** | Menos de `0,2%` das interações possíveis existem; explica o fracasso de métodos esparsos diretos sem fatoração. |
| Filmes sem gênero editorial | **7.080** (bruto) / **3.649** (elegíveis no treino) | Rótulos editoriais de gênero são incompletos e genéricos demais para agrupar gostos reais isoladamente. |
| Notas por usuário (mediana / p95 / máx) | `73` / `571` / `33.332` (mínimo `20`) | Usuários variados entre casuais e cinéfilos extremos. |
| Notas por filme (p25 / mediana / p95 / máx) | `2` / **`5`** / `1.080` / `102.929` | **Cauda longa severa:** metade dos filmes tem no máximo 5 notas na história inteira, enquanto sucessos passam de 100 mil. |
| Positivos relevantes (`rating >= 4.0`) | **15.938.231** (~`49,8%` das notas) | Define o limiar binário de gosto positivo alinhado ao uso prático de recomendação. |

### 1.2. Por que Divisão Temporal Global (e Não Aleatória)?

Em avaliação aleatória (*random split*), o modelo usa interações de **2023** para prever filmes que o usuário viu em **2015** — vazando tendências futuras e inflando métricas artificialmente. Por isso adotamos **cortes globais fixos em UTC (`80% / 10% / 10%`)**:

| Janela | Corte Temporal (UTC) | Notas Brutas | Usuários / Filmes no Bloco | Regras Aplicadas na Avaliação |
| :--- | :---: | :---: | :---: | :--- |
| **Treino** (`80%`) | `< 2018-10-03T07:21:45Z` | **25.600.163** | **170.491** usuários (`170.417` com ≥ 5 notas) / **50.977** filmes | Define o universo fixo de usuários e filmes elegíveis (`min_notas_usuario = 5`, `min_notas_filme = 1`). |
| **Validação** (`10%`) | `2018-10-03` a `2020-11-05` | `3.200.020` | `473.059` elegíveis / **`188.765` positivos** / **`6.374` usuários** avaliáveis | Mascara **apenas itens vistos no treino**; ranqueia todos os `50.977` candidatos elegíveis. Usado para calibração (v1→v2 e Fases 2–3). |
| **Teste** (`10%`) | `>= 2020-11-05T19:45:35Z` | `3.200.021` | `308.792` elegíveis / **`116.944` positivos** / **`4.275` usuários** avaliáveis | Mascara **treino + validação**. Fica congelado (`AVALIAR_TESTE = False`) até o grupo aprovar a configuração final. |

*(Por que milhões de notas na janela de validação/teste ficam fora dos elegíveis? Porque usuários novos pós-2018 — `2.636.566` notas na validação — e filmes lançados pós-2018 — `197.040` notas — não existiam no histórico de treino congelado.)*

---

## 2. Baselines e Fatoração de Matrizes (Fase 1) — Como Cada Algoritmo Funciona e Por Que Deu o Resultado Obtido

Na Fase 1 foram treinados **2 baselines** e **6 modelos de Fatoração de Matrizes**, que geram vetores latentes de usuários $P \in \mathbb{R}^{U \times k}$ e de filmes $Q \in \mathbb{R}^{I \times k}$. A principal descoberta da Fase 1 é a **separação radical entre erro de nota (`MAE`/`RMSE`) e qualidade de ranking no catálogo inteiro (`NDCG@10`)**.

### 2.1. Baselines de Referência (`baselines.py`)

- **`most_popular` (`MostPopularBaseline`):**
  - *Como funciona:* Modelo **não personalizado**; ranqueia filmes por $\log(1 + \#\text{positivos no treino})$ (`rating >= 4.0`). Para predição de nota, usa a média bayesiana suavizada do filme $(\sum r + 10\mu)/(n_i + 10)$.
  - *Impacto nos resultados:* Serve como régua mínima de personalização (`NDCG@10 = 0,0824`, `Coverage@10 = 0,58%`, `Gini = 0,9992`). Note que sua `ILD@10` (`0,7119`) parece alta apenas porque os 10 filmes mais populares da história pertencem a gêneros populares variados (ação, drama, fantasia, crime), não porque há personalização.
- **`bias_baseline` (`UserItemBiasBaseline`):**
  - *Como funciona:* Estima $\hat{r}_{ui} = \mu + b_u + b_i$ por updates alternados regularizados (`reg_user = 10.0`, `reg_item = 25.0`, `10` iterações), capturando o quanto o usuário é exigente ($b_u$) e o quanto o filme é bem avaliado na média ($b_i$).
  - *Impacto nos resultados:* Bom preditor linear de nota (`MAE = 0,6443`, `RMSE = 0,8724`), mas ruim para ranquear os `50.977` filmes (`NDCG@10 = 0,0325`, `Coverage = 0,13%`), pois empurra ao topo nichos superestimados por pouquíssimos votos ainda não totalmente amortecidos por `reg_item`.

### 2.2. Modelos de Predição Explícita de Notas (`MAE`/`RMSE`)

Seguindo *Bobadilla et al. (2024, arXiv:2410.17644)*, estes três modelos minimizam o **erro quadrático médio (MSE) apenas sobre os pares observados $(u,i) \in \Omega_{\text{treino}}$** via **Adam** (`batch_size = 131.072`, `ReduceLROnPlateau` com `factor=0.5`, early stopping em `val_mae`):

$$\mathcal{L}_{\text{exp}} = \frac{1}{|B|}\sum_{(u,i)\in B} (\hat{r}_{ui} - r_{ui})^2 + \lambda_f \left(\|p_u\|_2^2 + \|q_i\|_2^2\right) + \lambda_b \left(b_u^2 + b_i^2\right)$$

1. **`pmf` (*Probabilistic Matrix Factorization*, $k=64$):**
   - *Equação:* $\hat{r}_{ui} = \mu + p_u^\top q_i$ (`reg_factors = 0,05` na v2 vs. `0,02` na v1).
   - *Resultado e motivo:* Excelente na predição explícita (**`MAE = 0,6007`**, `RMSE = 0,8203` na v2; **`0,5989`** na v1). Porém, ao ranquear todo o catálogo (`50.977` itens), **`NDCG@10` cai para `0,0039`** (`0,0317` na v1). **Por quê?** Porque a função de custo nunca vê os `99,82%` de pares não avaliados; qualquer filme raro de cauda longa cujo $q_i$ alinhe por acaso com $p_u$ gera um $\hat{r}_{ui}$ artificialmente alto, sequestrando o Top-10 (veja `Novelty@10 = 21,90`).
2. **`biased_mf` (*Biased Matrix Factorization*, $k=64$):**
   - *Equação:* $\hat{r}_{ui} = \mu + b_u + b_i + p_u^\top q_i$ (`reg_factors = 0,08`, `reg_bias = 0,02` na v2 vs. `0,02 / 0,01` na v1).
   - *Resultado e motivo:* Referência em erro de nota (**`MAE = 0,5941`, `RMSE = 0,8107` na v1**; `0,6057` na v2 — pois regularização mais forte ajudou no piloto de 2.000 usuários com 38x menos notas/filme, enquanto na base completa de 25,6M a menor regularização da v1 teve mais capacidade de ajuste). Pelo mesmo motivo de ausência de negativos do `pmf`, o `NDCG@10` em todo o catálogo fica em `0,0025` (v2) / `0,0448` (v1).
3. **`nmf` (*Non-Negative Matrix Factorization*, $k=64$):**
   - *Equação:* $\hat{r}_{ui} = p_u^\top q_i$ com restrição rígida $P \ge 0, Q \ge 0$ por **gradiente projetado** (`clamp_(min=0.0)` após cada passo do Adam, sem `mu` nem vieses).
   - *Resultado e motivo:* Na v2, o scheduler reduziu `MAE` de `0,6190 → 0,6080`. Por exigir fatores puramente aditivos ($\ge 0$), não há cancelamento destrutivo entre dimensões: **cada uma das `64` colunas de $Q$ aprende um "tópico positivo de preferência"**. Apesar de não ranquear bem sozinho (`NDCG@10 = 0,0002`), sua matriz $Q \ge 0$ foi crucial na **Fase 2 (`nmf_dominant`)**, gerando os clusters mais equilibrados de todo o estudo.

### 2.3. Modelos de Ranking Implícito / Todo o Catálogo (Base das Fases 2 e 3)

Ao contrário dos modelos explícitos, estes três tratam as **interações faltantes como evidência implícita negativa** (ou zero espectral), tornando-se os verdadeiros recomendadores Top-10 usados como base nas Fases 2 e 3:

4. **`pure_svd` (*Truncated SVD Espectral*, $k=48$):**
   - *Como funciona:* Constrói a matriz esparsa $M \in \mathbb{R}^{U \times I}$ apenas com positivos (`rating >= 4.0`) ponderados por `pos_excess` ($w_{ui} = \max(r_{ui} - 3{,}0,\, 0{,}5)$, diferenciando notas `4.0`, `4.5` e `5.0`, e mantendo `0` nas demais entradas), e calcula a decomposição SVD truncada aleatorizada (`n_iter = 7`):
     $$M \approx U_k \Sigma_k V_k^\top, \quad P = U_k \Sigma_k, \quad Q = V_k$$
   - *Por que liderou o ranking (`NDCG@10 = 0,1427` em `7,74s`):*
     1. Trata implicitamente todas as ~`8,69` bilhões de células ausentes (`170.491 × 50.977`) como `0` de forma global e exata em erro de Frobenius (sem depender de amostragem aleatória de negativos).
     2. Os eixos de $V_k$ são ortogonais por construção, capturando os principais eixos de co-ocorrência de filmes populares e nichos culturais bem avaliados.
     3. Superou `most_popular` em **`+73,1%`** (`0,1427` vs. `0,0824`), embora com baixa cobertura de catálogo (`1,91%`), motivando diretamente a reordenação na Fase 3.

5. **`bpr_mf` (*Bayesian Personalized Ranking MF*, $k=96$):**
   - *Como funciona:* Otimiza diretamente a **ordem relativa** entre um item positivo $i$ e `neg_samples = 4` itens não vistos $j$ amostrados aleatoriamente por interação positiva (`reg = 2e-3`, `40` épocas máx., `patience = 6` com early stopping em `val_ndcg@10`):
     $$\mathcal{L}_{\text{BPR}} = -\frac{1}{|B|\cdot m}\sum_{(u,i)\in B}\sum_{s=1}^{m} \ln \sigma\big(\hat{x}_{ui} - \hat{x}_{uj_s}\big) + \text{reg}_{L2}, \quad \hat{x}_{ui} = p_u^\top q_i + b_i$$
   - *Por que obteve `NDCG@10 = 0,1192` e a maior cobertura saudável (`4,46%`):* Como otimiza diferenças par-a-par com $k=96$ e múltiplos negativos (`v1 → v2` subiu de `0,1117 → 0,1192`), distribui melhor a recomendação entre itens intermediários (`7,7x` mais filmes recomendados que `most_popular`). Porém, como penaliza fortemente itens negativos aleatórios sem diferenciá-los por exposição, os filmes pouco avaliados acumulam vetores próximos de um mesmo hemisfério (explicando `bpr_kmeans` concentrando `43%–53%` dos filmes em `C0` na Fase 2).

6. **`weighted_mf` (*Weighted Matrix Factorization* implícito, $k=64$):**
   - *Como funciona:* Trata cada positivo como alvo `1` e `neg_samples = 8` itens não vistos como alvo `0` ponderado por `neg_weight = 0,8`:
     $$\mathcal{L}_{\text{WMF}} = \text{MSE}(\hat{x}_{\text{pos}}, 1) + 0{,}8\cdot \text{MSE}(\hat{x}_{\text{neg}}, 0) + 0{,}10\cdot \text{reg}_{L2}$$
   - *Evolução v1 → v2 (`+198%` em `NDCG@10`):* Na v1 (`lr=3e-3`, `reg=1e-4`, `4` neg., `neg_weight=0.2`), o modelo sofria overfitting severo após a época 7 (`NDCG@10 = 0,0320`). Reduzir `lr` para `1e-3`, subir a regularização L2 para `0,10` e aumentar para `8` negativos (`peso 0,8`) eliminou o colapso e elevou o `NDCG@10` para **`0,0952`** (superando `most_popular`).

---

## 3. Algoritmos de Clusterização de Filmes (Fase 2) — Geometria e Interpretação

Todos os métodos agruparam os **`50.977` filmes elegíveis** sem ver `genres` de `movies.csv`:

1. **`svd_kmeans` e `bpr_kmeans` (`K-Means` em espaço latente normalizado L2, `k ∈ {10, 20, 30}`):**
   - *Como funciona:* Aplica normalização $\ell_2$ linha a linha em $Q$ ($q_i \leftarrow q_i / \|q_i\|_2$) antes de rodar `KMeans(n_init=10)`. Na esfera unitária, minimizar distância euclidiana $\|q_i - \mu_c\|_2^2 = 2 - 2\cos(q_i, \mu_c)$ equivale a maximizar similaridade do cosseno.
   - *Por que `bpr_kmeans` teve silhueta maior (`0,280–0,375`), mas pior equilíbrio (`43%–53%` em `C0`):* No espaço do `BPRMF`, a maioria dos filmes de cauda longa (mediana `2` notas no `C0`) se agrupa em uma calota estreita separada dos bolsões populares (visível no canto direito do `pca_2d_bpr_kmeans_k20.png`). Já o `svd_kmeans` (`silhueta ~0,10–0,15`) distribui melhor estilos e décadas (`C1/C2` Cinema Clássico/Autor, `C8` Blockbusters IMAX, `C13` Disney/Musicais vs. `C14` Studio Ghibli/Anime).

2. **`sparse_spherical` (*Spherical K-Means* direto na matriz esparsa, `k ∈ {10, 20, 29}`):**
   - *Como funciona:* Constrói a matriz esparsa normalizada `item × usuário` (`50.977 × 170.491`) sobre avaliações positivas (`>= 4.0`) e alterna atribuição por $\arg\max_c (x_i^\top \mu_c)$ com recálculo e renormalização $\ell_2$ dos centróides (`max_iter=25`).
   - *Por que falhou geometricamente (confirmando **H2**):* Com `99,82%` de zeros, filmes distintos quase não compartilham usuários exatos em comum (*maldição da esparsidade*); os cossenos esparsos ficam próximos de zero, resultando em **silhueta cosseno negativa em todas as escalas (`-0,0437` a `-0,0901`)** e estagnação na fronteira de diversidade da Fase 3.

3. **`nmf_dominant` (Fator Dominante do `NMF` em `64` dimensões):**
   - *Como funciona:* Como $Q \ge 0$, cada componente $k \in \{0,\dots,63\}$ indica afinidade não-negativa com um fator latente. Atribui $c_i = \arg\max_k Q_{ik}$ em **`0,003s`**.
   - *Por que produziu a partição mais equilibrada:* Evita o efeito "centro vazio vs. mega-cluster" da distância euclidiana/cosseno: o maior cluster tem apenas **`5,36%`** do catálogo (`entropia = 5,76` bits) e todos os `64` fatores ficam ativos com nichos limpos (ex.: `C0` Fantasia Sombria/Cult, `C7` Crime anos 70–90).

4. **`louvain_svd` (Comunidades em Grafo Top-20 de Cosseno, `resolution ∈ {0.8, 1.0, 1.2}`):**
   - *Como funciona:* Inspirado em *Keerthika et al. (2026)*, normaliza $Q_{\text{SVD}}$ ($\ell_2$), conecta cada filme aos `20` vizinhos mais similares com cosseno `>= 0,25` (grafo simétrico ponderado), executa otimização de **modularidade de Louvain** e funde micro-comunidades (`< 15` filmes) ao centróide principal mais próximo.
   - *Por que dominou a fronteira Pareto na Fase 3:* Louvain não impõe células convexas de tamanho fixo; ele descobre comunidades naturais ao longo do grafo de co-preferência (`42` grupos em `r=0.8`, `52` em `r=1.0`, `59` em `r=1.2`). Note que sua silhueta cosseno global é negativa (`~ -0,08`) porque comunidades alongadas/conectadas por caminho em grafo não precisam ser bolas convexas globais — mas funcionam **muito melhor** como unidades semânticas para diversificar listas sem destruir relevância.

---

## 4. Estratégias de Reordenação (Fase 3) e Métricas de Avaliação

Dada a lista Top-`200` de candidatos $(i, \hat{r}_{ui})$ produzida por um recomendador base (`pure_svd`, `bpr_mf` ou `weighted_mf`), selecionamos os `K=10` filmes finais por usuário:

| Estratégia | Formulação Algorítmica (`strategies.py`) | Comportamento Observado nos Dados |
| :--- | :--- | :--- |
| **`no_cluster`** (Base) | Seleciona diretamente os `10` maiores escores do modelo base. | Maximiza relevância pura (`NDCG@10`), mas concentra até `7,4–8,4` itens de um único cluster no Top-10. |
| **`mmr_cluster`** (`λ ∈ [0.85..0.15]`) | Normaliza relevâncias $\tilde{r}_i \in [0,1]$ e escolhe iterativamente $\arg\max_{i \notin S} \Big[\lambda \tilde{r}_i - (1-\lambda)\frac{\text{contagem}(c_i, S)}{|S|}\Big]$. | Com $\lambda$ alto (`0.70–0.85`) em `bpr_kmeans`, chega a **subir levemente o `NDCG@10` acima do baseline** nos 3 modelos; com $\lambda \in [0.30, 0.50]$ em `louvain_svd_r0.8`, eleva `ILD@10` mantendo `>= 95%` da relevância. |
| **`smmr_cluster`** (*SIGIR 2025*, `λ ∈ [0.70..0.30]`) | Calcula as mesmas utilidades MMR $u_i$ e amostra o próximo item via Softmax $P(i) \propto \exp(u_i / \tau)$ ($\tau = 0{,}12$ no sweep completo). | **Dobra a cobertura do catálogo** (`1,91% → 4,27%` no `pure_svd`; `4,46% → 6,56%` no `bpr_mf`; `1,51% → 2,86%` no `weighted_mf`) e reduz o `Gini`, trocando determinismo de topo por exploração da cauda. |
| **`cluster_quota`** (`max ∈ {1, 2, 3}`) | Percorre os candidatos ordenados e aceita um filme somente se `contagem(c_i) < max`; se não atingir 10 itens, completa com o excedente ordenado. | Controle determinístico e transparente: sobre `louvain_svd_r0.8` no `pure_svd`, `max=2` retém **`97,6%` do `NDCG@10`** (`0,1427 → 0,1392`), eleva `ILD@10` (`0,6695 → 0,6927`) e salta de `2,54 → 6,85` clusters distintos; `max=1` força `~10` clusters distintos mantendo `>= 90%` do `NDCG@10`. |

### Glossário das Métricas (`evaluation/metrics.py` e `evaluator.py`)

- **Erro de predição (pares observados):** `MAE` (erro absoluto médio) e `RMSE` (raiz do erro quadrático médio), calculados sobre as `473.059` notas elegíveis da validação.
- **Relevância Top-10:**
  - `Precision@10`: fração dos 10 recomendados que são positivos (`>= 4.0`) na janela futura.
  - `Recall@10`: fração dos positivos futuros do usuário recuperados no Top-10.
  - `NDCG@10`: ganho cumulativo descontado normalizado (dá peso $\frac{1}{\log_2(\text{pos}+1)}$ maior para acertos no topo da lista).
- **Diversidade e novidade intra-lista:**
  - `ILD_genre@10`: distância média de cosseno $1 - \cos(g_a, g_b)$ entre todos os pares distintos no Top-10 usando vetores binários L2-normalizados dos gêneros editoriais (`compute_ild_batch`). Mede diversidade temática **independente** dos clusters usados no re-ranking.
  - `Novelty@10` (*Vargas & Castells, 2011*): média da auto-informação $-\log_2 p(i)$ dos itens recomendados, em que $p(i) = \text{contagem\_treino}(i)/\text{total\_notas\_treino}$ (maior = itens menos óbvios).
  - `Clusters Distintos@10` e `Máx/Cluster@10`: quantos grupos distintos da clusterização aparecem no Top-10 e o máximo de itens repetidos do mesmo grupo.
- **Diversidade agregada no catálogo (`50.977` filmes):**
  - `Coverage@10`: fração de filmes diferentes recomendados ao menos uma vez entre todos os `6.374` usuários.
  - `Entropy@10` (bits): entropia de Shannon $-\sum p_i \log_2 p_i$ da frequência de exposição dos filmes.
  - `Gini@10`: coeficiente de desigualdade (`0` = exposição igualitária; `1` = concentração total em poucos sucessos).
- **Qualidade intrínseca dos clusters (Fase 2):**
  - `Silhueta (Cosseno / Euclidiana)`: coesão intra-cluster vs. separação para o cluster vizinho mais próximo em amostra estratificada de `5.000` filmes.
  - `Entropia de Tamanhos (bits)`: quão balanceada é a distribuição de filmes entre os clusters ($\log_2 C$ no máximo teórico uniforme).

---

## 5. Leituras Relacionadas no Repositório

- Resumo executivo e hiperparâmetros v1→v2 da Fase 1: [`docs/treinamento_att.md`](treinamento_att.md) e [`docs/guia_fase1_treino_mf.md`](guia_fase1_treino_mf.md)
- Tabelas completas, gráficos Pareto/PCA e exemplos qualitativos das 432 variações: [`docs/fase2_3_resultados.md`](fase2_3_resultados.md)
