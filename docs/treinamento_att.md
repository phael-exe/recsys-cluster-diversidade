# Atualização do Treinamento — Fase 1 (`treinamento_att.md`)

Documento consolidado com a descrição de cada parte do notebook `notebooks/01_treinamento_mf_colab.ipynb`, as melhorias de treinamento (`v1 → v2`), todos os parâmetros com justificativa e o espaço para os **resultados oficiais da base completa (ML-32M v2)** assim que a execução no Colab Pro for concluída e versionada.

---

## 1. Resumo das Partes do Notebook (`01_treinamento_mf_colab.ipynb`)

- **Parte 1 — Configuração e Parâmetros:** Define repositório (`recsys-cluster-diversidade`), pasta do Drive (`1FfpLWylCAgML0z1XDNl6NrneCK6njvBg`), `BATCH_SIZE=131072`, `PILOTO=False` e usa `USAR_PRESETS_CALIBRADOS=True` com a tabela completa de parâmetros e justificativas.
- **Parte 2 — Ambiente, GitHub e Dados:** Confere GPU CUDA (`L4` + `High-RAM`), monta `/content/drive` para salvar saídas em `MyDrive/recsys_cluster_diversidade/`, clona o repo privado via secret `GITHUB_TOKEN`, instala sem mexer nas libs do Colab (`--no-deps`) e baixa `ml32m_preparado_ee1cff3601a62ff7.zip`.
- **Parte 3 — Protocolo Temporal e Registro:** Carrega `treino.parquet` (`25.600.163` notas, `170.491` usuários, `50.977` filmes elegíveis), `validacao.parquet` (`6.374` usuários avaliáveis com positivo `>= 4.0`) e `catalogo.parquet`, exportando `hiperparametros_justificativas.csv`.
- **Parte 4 — Treinamento (2 Baselines + 6 Modelos MF):** Treina `most_popular`, `bias_baseline`, `pmf`, `biased_mf`, `nmf`, `pure_svd`, `bpr_mf` e `weighted_mf`, salvando `P.npy`, `Q.npy`, `b_u.npy`, `b_i.npy`, `user_ids.npy`, `movie_ids.npy` e `model_meta.json` no Drive após cada modelo.
- **Parte 5 — Gráficos e Tabela Comparativa:** Gera `convergencia_validacao.png` (evolução de `val_mae` e `val_ndcg@10` por época), `curvas_validacao_mf.png` (`Precision@N`, `Recall@N`, `NDCG@N`, `ILD_genre@N`, `Novelty@N` para `N=1..10`) e `summary_validacao.csv`.
- **Parte 6 — Teste Congelado e Ponte para Fases 2 e 3:** Mantém `AVALIAR_TESTE=False` durante seleção na validação e prepara os insumos (`Q.npy` e `P.npy`) para a **Fase 2 (Clusterização)** e **Fase 3 (Diversidade MMR/SMMR e Cotas)**.

---

## 2. Todos os Parâmetros Usados na v2 e o Porquê

| Parâmetro | Valor v2 | Por que foi usado / alterado |
| :--- | :--- | :--- |
| `n_factors` ($k$) | `64` (`PMF`/`BiasedMF`/`NMF`/`WMF`), `48` (`PureSVD`), `96` (`BPRMF`) | `64` equilibra semântica e custo para clusterizar 50.977 filmes; no piloto, `PureSVD` atingiu pico em `k=48` (`NDCG@10=0,1662`) e `BPRMF` subiu com `k=96` (`0,1168 → 0,1231`). |
| `lr` + `ReduceLROnPlateau` | `3e-3` (`1e-3` no `WeightedMF`), `factor=0.5`, `lr_patience=2`, `min_lr=1e-4` | Reduz oscilações perto do mínimo na validação sem encerrar cedo demais; `1e-3` evita divergência/overfitting inicial no `WeightedMF`. |
| `reg_factors` / `reg_bias` | `BiasedMF` (`0.08`/`0.02`), `PMF`/`NMF` (`0.05`/`0`), `BPRMF` (`2e-3`), `WMF` (`0.10`) | Reduziu `MAE` do `BiasedMF` no piloto (`0,6786 → 0,6670`) e eliminou o colapso pós-época 7 do `WeightedMF` (`NDCG@10` `0,0825 → 0,1132`). |
| `epochs` / `patience` | `30–40` máx., `patience=5–6` com restauração do melhor checkpoint | Dá fôlego ao `BPRMF` (que evoluía além de 15 épocas) enquanto protege `WMF` e MF explícita contra overfitting. |
| `batch_size` | `131072` (Colab L4) / `32768` (piloto local) | ~196 passos por época nos 25,6M registros (~1–2s/época na L4) com gradientes estáveis. |
| `neg_samples` / `neg_weight` | `BPRMF` (`4` neg.), `WeightedMF` (`8` neg., `neg_weight=0.8`) | Reduz variância na amostragem sobre 50.977 itens e melhora fortemente a ordenação Top-10. |
| `PureSVD` (`weighting`) | `pos_excess` (`rating - 3.0` para `rating >= 4.0`), `n_iter=7` | Alinhado ao protocolo e ao planejamento (*Truncated SVD*); diferencia notas 4.0, 4.5 e 5.0 e liderou o ranking no piloto em `<1s`. |

---

## 3. Histórico de Resultados

### 3.1. Execução v1 na Base Completa ML-32M (Colab L4, `15` épocas, `6.374` usuários na validação)

| Modelo | Épocas (melhor) | MAE ↓ | RMSE ↓ | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ | ILD@10 ↑ | Novelty@10 ↑ | Coverage@10 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `most_popular` | — | — | — | 0,0695 | 0,0330 | 0,0824 | 0,7119 | 8,8777 | 0,0058 |
| `bias_baseline` | 10 iters | 0,6443 | 0,8724 | 0,0263 | 0,0147 | 0,0325 | 0,7815 | 13,6183 | 0,0013 |
| `pmf` | 8 (5) | 0,5989 | 0,8177 | 0,0258 | 0,0149 | 0,0317 | 0,7556 | 19,0582 | 0,0788 |
| `biased_mf` | 8 (5) | **0,5941** | **0,8107** | 0,0370 | 0,0220 | 0,0448 | 0,7447 | 17,4769 | 0,0894 |
| `nmf` | 14 (11) | 0,6190 | 0,8422 | 0,0004 | 0,0002 | 0,0003 | **0,8043** | **24,3858** | 0,0046 |
| `bpr_mf` | 15 (sem ES) | — | — | **0,0961** | **0,0443** | **0,1117** | 0,6519 | 10,2740 | 0,0346 |
| `weighted_mf` | 15 (sem ES) | — | — | 0,0301 | 0,0129 | 0,0320 | 0,6532 | 14,1670 | **0,1448** |

### 3.2. Validação da v2 no Piloto Local (`2.000` usuários, `27.158` filmes, `1.028` usuários na validação)

| Modelo | MAE ↓ | RMSE ↓ | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ | ILD@10 ↑ | Novelty@10 ↑ | Coverage@10 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `most_popular` | — | — | 0,0891 | 0,0398 | 0,1021 | 0,7000 | 9,6045 | 0,0080 |
| `bias_baseline` | 0,6963 | 0,9451 | 0,0571 | 0,0311 | 0,0625 | 0,6801 | 10,9985 | 0,0030 |
| `pmf` | 0,6812 | 0,9407 | 0,0205 | 0,0102 | 0,0231 | 0,7646 | 16,0372 | **0,0522** |
| `biased_mf` | **0,6670** | **0,9175** | 0,0207 | 0,0110 | 0,0229 | 0,7492 | 16,0237 | 0,0409 |
| `nmf` | 0,7064 | 0,9601 | 0,0032 | 0,0010 | 0,0033 | **0,7850** | **17,1516** | 0,0011 |
| `pure_svd` | — | — | **0,1397** | **0,0754** | **0,1662** | 0,6684 | 10,3679 | 0,0314 |
| `bpr_mf` | — | — | 0,1054 | 0,0506 | 0,1227 | 0,6800 | 10,0662 | 0,0274 |
| `weighted_mf` | — | — | 0,0994 | 0,0485 | 0,1132 | 0,6866 | 9,7803 | 0,0130 |

---

## 4. Resultados Oficiais ML-32M v2 (Execução Completa Colab Pro L4, `6.374` usuários na validação)

Execução concluída no Colab Pro (`resultados_ml32m_v2/` no Google Drive e notebook versionado no commit `2ec96e2`).

| Modelo | Épocas / Tempo | MAE ↓ | RMSE ↓ | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ | ILD@10 ↑ | Novelty@10 ↑ | Coverage@10 ↑ | Entropy@10 ↑ | Gini@10 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pure_svd` | `7,74s` (`k=48`) | — | — | **0,1223** | **0,0596** | **0,1427** | 0,6695 | 10,2491 | 0,0191 | 8,3807 | 0,9952 |
| `bpr_mf` | 23 ep. (pico 17) | — | — | 0,1019 | 0,0489 | 0,1192 | 0,6499 | 10,4026 | 0,0446 | 8,4482 | 0,9936 |
| `weighted_mf` | 23 ep. (pico 18) | — | — | 0,0820 | 0,0388 | 0,0952 | 0,6710 | 10,0066 | 0,0151 | 7,5448 | 0,9972 |
| `most_popular` | — | — | — | 0,0695 | 0,0330 | 0,0824 | 0,7119 | 8,8777 | 0,0058 | 5,7679 | 0,9992 |
| `bias_baseline` | 10 iters | 0,6443 | 0,8724 | 0,0263 | 0,0147 | 0,0325 | 0,7815 | 13,6183 | 0,0013 | 3,8377 | 0,9998 |
| `pmf` | 35 ep. | **0,6007** | **0,8203** | 0,0039 | 0,0021 | 0,0039 | 0,7893 | 21,9037 | **0,0767** | **9,5075** | **0,9857** |
| `biased_mf` | 35 ep. | 0,6057 | 0,8254 | 0,0027 | 0,0016 | 0,0025 | 0,7587 | 22,7281 | 0,0258 | 7,8560 | 0,9961 |
| `nmf` | 35 ep. | 0,6080 | 0,8256 | 0,0002 | 0,0001 | 0,0002 | **0,8503** | **24,5022** | 0,0094 | 4,6132 | 0,9996 |

### 4.1. Comparativo v1 vs. v2 e Principais Achados para o Artigo

1. **`PureSVD` assumiu a liderança do ranking Top-10 em todo o catálogo:** rodou em **7,74 segundos** sobre os `15,5M` positivos (`170.491 × 50.977`) e atingiu **`NDCG@10 = 0,1427`** (**+73,1%** sobre `most_popular = 0,0824`), **`Precision@10 = 0,1223`** e **`Recall@10 = 0,0596`** — validando a escolha do planejamento por *Truncated SVD*.
2. **`BPRMF` e `WeightedMF` evoluíram fortemente na v2:**
   - `bpr_mf` subiu de `NDCG@10 = 0,1117` (v1) → **`0,1192`** (v2), elevando também a cobertura de `3,46%` → **`4,46%`** (**7,7x** a cobertura de `most_popular`).
   - `weighted_mf` saltou de `NDCG@10 = 0,0320` (v1) → **`0,0952`** (v2, **+198%**, superando `most_popular`), provando o efeito da regularização calibrada (`0.10`), `lr=1e-3` e `8` negativos.
3. **`NMF` melhorou em erro explícito na v2 (`MAE`: `0,6190 → 0,6080`):** mantendo $P \ge 0, Q \ge 0$, oferece embeddings interpretáveis para agrupamento pelo fator dominante na Fase 2.
4. **Lição importante de escala em regularização (`BiasedMF` e `PMF`):**
   - No piloto (`670K` notas), `reg_factors = 0.08` foi ótimo porque havia 38x menos avaliações por filme.
   - Na base completa (`25,6M` notas), `reg = 0.02 / 0.01` da **v1** foi superior para predição explícita (**`biased_mf` v1: `MAE = 0,5941`, `RMSE = 0,8107`** vs. `0,6057` na v2; **`pmf` v1: `MAE = 0,5989`** vs. `0,6007` na v2). Como ambas as pastas (`resultados_ml32m/` e `resultados_ml32m_v2/`) estão preservadas no Drive, já temos os melhores checkpoints de cada família.
5. **Motivação direta para as Fases 2 e 3:** os melhores rankers (`pure_svd` com `ILD = 0,6695` e `Coverage = 1,91%`; `bpr_mf` com `ILD = 0,6499` e `Coverage = 4,46%`) concentram as listas em poucos gêneros/itens populares comparados aos modelos latentes explícitos (`ILD ~0,76–0,85`), abrindo exatamente o espaço para **clusterização dos filmes (`Q.npy`) + reordenação (`MMR`/`SMMR` e cotas)**.

